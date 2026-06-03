"""
Phase B3 — 定向 SFT 循环: 训练 bridge 神经元, 直到 Gemma 能从 Q 直接答出 233

训练样本:
  [abduct]  输入 = (Q + 正确答案A + "补推导过程")   目标 = 过程文本(正确推导)
  [forward] 输入 = (仅 Q, thinking)                目标 = thought(过程) + response(正确代码)
            ← 这是测试用的真实目标

模式:
  --mode abduct  (默认, 忠于用户描述): 只训 [abduct]→过程, 测 forward Q→A 能否迁移
  --mode mixed   : 同时训 [abduct] + [forward] (课程式, 桥接神经元被双向强化)

循环: 每 TEST_EVERY 步, 贪心从 Q 生成, check trace_n13; 通过即停, 否则继续 (至 MAX_STEPS)。
只训练 bridge 池 (delta 参数化, base 冻结), hook 移植自 amr_wtf/phase28d。

产出: outputs/phaseB3_<mode>.txt + phaseB3_<mode>_deltas.pt
"""
import sys, json, time, re, argparse
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).parent))
import common as C

DEVICE = C.DEVICE
LR = 5e-4
MAX_STEPS = 120
TEST_EVERY = 20
MAX_NEW_TEST = 2000

# 正确推导过程 (P/A/D/B 框架, 来自 REPORT_leetcode233.txt)
PROCESS_TARGET = """让我用数位 DP 来解这题。关键是逐位统计数字 1 出现的次数。

对每个位权 $P = 1, 10, 100, \\dots$，把 $n$ 分解为三部分：
- $A = n / (P \\times 10)$ —— 前缀（比当前位更高的部分）
- $D = (n / P) \\bmod 10$ —— 当前位的数字
- $B = n \\bmod P$ —— 后缀（比当前位更低的部分）

当前位上数字 1 的出现次数分两块：
1. 前缀贡献 $A \\times P$：前缀取 $0 \\dots A-1$ 时，当前位可自由为 1，后缀任意，共 $A \\times P$ 个。
2. 当前位贡献，看 $D$：
   - $D > 1$：当前位为 1 的那一整段后缀都 $\\le n$，贡献 $P$。
   - $D = 1$：后缀只能取 $0 \\dots B$，贡献 $B + 1$。
   - $D = 0$：当前位到不了 1，贡献 0。

验证 $n = 13$：
- $P=1$：$A=1, D=3, B=0$。前缀 $A\\times P=1$；$D>1$ 加 $P=1$。小计 2。
- $P=10$：$A=0, D=1, B=3$。前缀 0；$D=1$ 加 $B+1=4$。小计 4。
合计 $2 + 4 = 6$。✓ 然后每轮 $P \\times 10$（$n$ 不变），循环到 $P > n$ 即止。"""


def build_plain(tok, user_text, target_text, turn_end):
    """plain response 训练样本: prompt(no-think) + target + turn_end. 返回 full_ids, span_start."""
    msgs = [{"role": "user", "content": user_text}]
    pre = tok.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_tensors="pt", return_dict=True, enable_thinking=False,
    )
    prompt_ids = pre["input_ids"][0].tolist()
    span = len(prompt_ids)
    tgt = tok.encode(target_text, add_special_tokens=False)
    full = prompt_ids + tgt + [turn_end]
    return torch.tensor([full], dtype=torch.long, device=DEVICE), span


def build_thinking(tok, ch, user_text, cot_text, resp_text):
    """thinking 训练样本: prompt + <|channel>thought\\n cot \\n<channel|>\\n resp <turn|>."""
    msgs = [{"role": "user", "content": user_text}]
    pre = tok.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_tensors="pt", return_dict=True, enable_thinking=True,
    )
    prompt_ids = pre["input_ids"][0].tolist()
    span = len(prompt_ids)
    cot_ids = tok.encode(cot_text, add_special_tokens=False)
    resp_ids = tok.encode(resp_text, add_special_tokens=False)
    assistant = ([ch["ch_open"], ch["thought"], ch["nl"]] + cot_ids
                 + [ch["nl"], ch["ch_close"], ch["nl"]] + resp_ids + [ch["turn_end"]])
    full = prompt_ids + assistant
    return torch.tensor([full], dtype=torch.long, device=DEVICE), span


def make_hooks(model, layers, by_layer, hidden):
    deltas, idx_dev, hooks = {}, {}, []
    for L, indices in by_layer.items():
        idx_dev[L] = torch.tensor(indices, dtype=torch.long, device=DEVICE)
        n = len(indices)
        deltas[L] = nn.ParameterDict({
            "gate": nn.Parameter(torch.zeros(n, hidden, dtype=torch.bfloat16, device=DEVICE)),
            "up":   nn.Parameter(torch.zeros(n, hidden, dtype=torch.bfloat16, device=DEVICE)),
            "down": nn.Parameter(torch.zeros(hidden, n, dtype=torch.bfloat16, device=DEVICE)),
        })
    for L in by_layer:
        layer = layers[L]; idx = idx_dev[L]
        dg, du, dd = deltas[L]["gate"], deltas[L]["up"], deltas[L]["down"]
        def mk_proj(idx_l, d_l):
            def hook(m, args, output):
                contrib = args[0] @ d_l.T
                out = output.clone()
                out[..., idx_l] = out[..., idx_l] + contrib
                return out
            return hook
        def mk_down(idx_l, d_l):
            def hook(m, args, output):
                return output + args[0].index_select(-1, idx_l) @ d_l.T
            return hook
        hooks.append(layer.mlp.gate_proj.register_forward_hook(mk_proj(idx, dg)))
        hooks.append(layer.mlp.up_proj.register_forward_hook(mk_proj(idx, du)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(mk_down(idx, dd)))
    return deltas, hooks


def probe_kw_helper(model, full_ids, span):
    """探测 model 支持的 logits_to_keep kwarg, 返回 (kw_or_None, K)。"""
    K = full_ids.shape[1] - span + 1
    for kw in ("logits_to_keep", "num_logits_to_keep"):
        try:
            with torch.no_grad(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                p = model(input_ids=full_ids, use_cache=False, **{kw: K})
            if p.logits.shape[1] == K:
                del p; torch.cuda.empty_cache(); return kw, K
            del p
        except (TypeError, ValueError):
            continue
    return None, K


def sft_loss(model, full_ids, span_start, logits_kw, K):
    fwk = {"input_ids": full_ids, "use_cache": False}
    if logits_kw:
        fwk[logits_kw] = K
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        out = model(**fwk)
    if logits_kw:
        shift_logits = out.logits[:, :-1, :]
    else:
        shift_logits = out.logits[:, span_start - 1:-1, :]
    shift_labels = full_ids[:, span_start:]
    return F.cross_entropy(shift_logits.float().view(-1, shift_logits.size(-1)),
                           shift_labels.reshape(-1))


def test_forward(model, tok, eos_ids, user_q, span_start_unused):
    """贪心从 Q (thinking) 生成, 返回 (text, pass_bool, signals)."""
    msgs = [{"role": "user", "content": user_q}]
    pre = tok.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_tensors="pt", return_dict=True, enable_thinking=True,
    )
    span = pre["input_ids"].shape[1]
    model.eval()
    with torch.no_grad(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        out = model.generate(
            input_ids=pre["input_ids"].to(DEVICE),
            attention_mask=pre["attention_mask"].to(DEVICE),
            max_new_tokens=MAX_NEW_TEST, do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
            eos_token_id=eos_ids, use_cache=True,
        )
    ids = out[0, span:].cpu().tolist()
    while ids and ids[-1] in eos_ids:
        ids = ids[:-1]
    text = tok.decode(ids, skip_special_tokens=False)
    model.train()
    return text, C.trace_n13(text), C.check_signals(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["abduct", "mixed"], default="abduct")
    ap.add_argument("--pool", choices=["bridge", "census", "random"], default="bridge",
                    help="bridge=phaseB2 溯因池(142); census=phase28d cot-active(300); "
                         "random=匹配 bridge 层分布的随机对照(142, 排除 bridge∪census∪K30)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    mode = args.mode
    tag = f"{mode}_{args.pool}"
    print(f"[mode] {mode}  [pool] {args.pool}")

    bridge_pool = json.loads((C.OUT_DIR / "phaseB2_pool.json").read_text(encoding="utf-8"))["pool"]
    if args.pool == "bridge":
        pool = bridge_pool
    elif args.pool == "census":  # 复用 phase28d 选好的 300 cot-active 神经元 (assets/census_pool.json)
        pool = [{"layer": p["layer"], "index": p["index"], "id": p.get("id", f"L{p['layer']}#{p['index']}")}
                for p in C.load_census_pool()]
    else:  # random: 匹配 bridge 每层个数, 随机抽 index, 排除 bridge∪census∪K30
        import random as _rnd
        _rnd.seed(args.seed)
        census_pool = C.load_census_pool()
        forbid = C.k30_exclude()
        for p in bridge_pool:
            forbid.add((p["layer"], p["index"]))
        for p in census_pool:
            forbid.add((p["layer"], p["index"]))
        per_layer_count = defaultdict(int)
        for p in bridge_pool:
            per_layer_count[p["layer"]] += 1
        DIM = 12288  # L15-32 matryoshka full width
        pool = []
        for L, k in per_layer_count.items():
            avail = [i for i in range(DIM) if (L, i) not in forbid]
            for i in _rnd.sample(avail, k):
                pool.append({"layer": L, "index": i, "id": f"L{L}#{i}"})
        print(f"[random] seed={args.seed} 匹配 bridge 层分布, 排除 {len(forbid)} 个已知神经元")
    by_layer = defaultdict(list)
    for p in pool:
        by_layer[p["layer"]].append(p["index"])
    print(f"[pool] {len(pool)} 神经元, 层分布: "
          + " ".join(f"L{L}:{len(v)}" for L, v in sorted(by_layer.items())))

    model, tok = C.load_model_and_tok(train=True)
    layers = C.get_layers(model)
    hidden = model.config.text_config.hidden_size
    eos_ids = C.get_eos_ids(tok)
    ch = C.channel_ids(tok)
    user_q, correct_a = C.load_qa()

    # 训练样本
    from phaseB1_elicit_bridge import ABDUCT_INSTR
    abduct_prompt = ABDUCT_INSTR.format(q=user_q, a=correct_a)
    abd_ids, abd_span = build_plain(tok, abduct_prompt, PROCESS_TARGET, ch["turn_end"])
    fwd_ids, fwd_span = build_thinking(tok, ch, user_q, PROCESS_TARGET,
                                       correct_a.replace("```cpp\n", "").replace("\n```", ""))
    print(f"[sample] abduct: span={abd_span} total={abd_ids.shape[1]} | "
          f"forward: span={fwd_span} total={fwd_ids.shape[1]}")

    deltas, hooks = make_hooks(model, layers, by_layer, hidden)
    n_train = sum(p.numel() for L in deltas for p in deltas[L].parameters())
    print(f"[delta] trainable {n_train/1e6:.2f}M")

    # 显存配置
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    inner = model.model.language_model
    inner.config.use_cache = False
    if hasattr(inner, "gradient_checkpointing_enable"):
        inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for Lo in inner.layers:
        if hasattr(Lo, "gradient_checkpointing"):
            Lo.gradient_checkpointing = True

    # 探测 logits_to_keep
    def probe_kw(full_ids, span):
        K = full_ids.shape[1] - span + 1
        for kw in ("logits_to_keep", "num_logits_to_keep"):
            try:
                with torch.no_grad(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    p = model(input_ids=full_ids, use_cache=False, **{kw: K})
                if p.logits.shape[1] == K:
                    del p; torch.cuda.empty_cache(); return kw, K
                del p
            except (TypeError, ValueError):
                continue
        return None, K
    abd_kw, abd_K = probe_kw(abd_ids, abd_span)
    fwd_kw, fwd_K = probe_kw(fwd_ids, fwd_span)

    params = [p for L in deltas for p in deltas[L].parameters()]
    optim = torch.optim.AdamW(params, lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=MAX_STEPS, eta_min=1e-6)

    # baseline 测试
    print(f"\n{'='*70}\n baseline 测试 (训练前 Q->A)\n{'='*70}")
    bt, bpass, bsig = test_forward(model, tok, eos_ids, user_q, None)
    print(f"  pass={bpass}  signals={bsig}")

    print(f"\n{'='*70}\n SFT 循环 (mode={mode}, max={MAX_STEPS}, test every {TEST_EVERY})\n{'='*70}")
    model.train()
    log = [f"mode={mode} pool_src={args.pool} pool={len(pool)} trainable={n_train/1e6:.2f}M",
           f"baseline pass={bpass} signals={bsig}"]
    rounds = []
    t0 = time.time()
    passed_at = None
    for step in range(1, MAX_STEPS + 1):
        loss = sft_loss(model, abd_ids, abd_span, abd_kw, abd_K)
        if mode == "mixed":
            loss = loss + sft_loss(model, fwd_ids, fwd_span, fwd_kw, fwd_K)
        loss.backward(); optim.step(); sched.step(); optim.zero_grad(set_to_none=True)
        if step % 5 == 0 or step == 1:
            print(f"  step {step:>3}/{MAX_STEPS}  loss={loss.item():.4f}  ({time.time()-t0:.0f}s)")
        torch.cuda.empty_cache()
        if step % TEST_EVERY == 0:
            txt, ok, sig = test_forward(model, tok, eos_ids, user_q, None)
            cpp = re.search(r"class Solution.*?\};", txt, re.DOTALL)
            print(f"  [test @ {step}] PASS={ok}  signals={sig}")
            rounds.append({"step": step, "loss": loss.item(), "pass": ok, "signals": sig,
                           "cpp": cpp.group(0) if cpp else None})
            log.append(f"\n--- test @ step {step} loss={loss.item():.4f} PASS={ok} ---\n"
                       f"signals={sig}\n{txt[:3000]}")
            if ok and passed_at is None:
                passed_at = step
                print(f"  🎉 通过! step {step}. 继续训完以确认稳定性。")
    print(f"\n[done] {time.time()-t0:.0f}s  passed_at={passed_at}")

    for h in hooks:
        h.remove()
    log.insert(0, f"RESULT pool_src={args.pool} passed_at={passed_at}")
    (C.OUT_DIR / f"phaseB3_{tag}.txt").write_text("\n".join(log), encoding="utf-8")
    delta_state = {f"L{L}_{k}": v.detach().cpu() for L in deltas for k, v in deltas[L].items()}
    delta_state["_pool"] = pool
    delta_state["_passed_at"] = passed_at
    delta_state["_rounds"] = rounds
    torch.save(delta_state, C.OUT_DIR / f"phaseB3_{tag}_deltas.pt")
    print(f"[save] phaseB3_{tag}.txt + phaseB3_{tag}_deltas.pt")


if __name__ == "__main__":
    main()
