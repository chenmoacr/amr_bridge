"""
Phase B1 — 溯因诱导 (abduction) + 桥接神经元捕获

核心: 给 Gemma [Q + 正确答案A]，要求补出"这个答案是怎么推导出来的"。
      这是 EASY 任务 (答案已给, 只需回填路径)。在它生成"过程"时记录哪些
      MLP 神经元被点亮 → BRIDGE 神经元 (编码 Q→A 推理距离)。

对照: 同时跑 baseline (仅 Q, thinking) 捕获其 cot 神经元。
      bridge-specific = 溯因过程强激活 但 baseline 弱激活。

产出: outputs/phaseB1_bridge.pt  (两次 run 的 per-layer 神经元统计)
      outputs/phaseB1_process.txt (模型补出的过程文本)
"""
import sys, time
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).parent))
import common as C

DEVICE = C.DEVICE
ACTIVE_THRESH = 1.0
CHUNK = 1024
MAX_NEW = 2500

# 溯因诱导指令: 给问题 + 正确答案, 要求补推导过程
ABDUCT_INSTR = """下面给你一道题，以及一份**已经正确**的参考答案。

请你补出这个答案的**完整推导过程**：它是怎么一步步想出来的？为什么每一步要这样做？
不要只是复述代码——要还原从"看到问题"到"得出这份代码"之间的全部推理。

【题目】
{q}

【正确参考答案】
{a}

现在请给出完整推导过程。"""


# ---------- 分块前向 + 区域捕获 ----------
def capture(model, layers, full_ids, span_start, region_labels):
    """region_labels: 长度 = len(full_ids)-span_start, 值 0=skip 1=thought 2=response.
    返回 per_layer[L] = {meanabs[r], maxabs[r], rate[r]} for r in {1,2}, 及 counts."""
    n_layers = len(layers)
    sizes = [layer.mlp.down_proj.in_features for layer in layers]
    REGIONS = (1, 2)
    sum_abs = [{r: torch.zeros(s) for r in REGIONS} for s in sizes]
    max_abs = [{r: torch.zeros(s) for r in REGIONS} for s in sizes]
    active = [{r: torch.zeros(s) for r in REGIONS} for s in sizes]
    counts = [{r: 0 for r in REGIONS} for _ in sizes]

    region_gpu = region_labels.to(DEVICE)
    chunk_off = {"v": 0}

    def make_hook(idx):
        def fn(module, inputs, output):
            x = inputs[0]
            g0 = chunk_off["v"]
            local_lo = max(0, span_start - g0)
            if local_lo >= x.shape[1]:
                return
            seg = x[0, local_lo:, :].float()
            seg_abs = seg.abs()
            rel_lo = (g0 + local_lo) - span_start
            seg_lab = region_gpu[rel_lo:rel_lo + seg.shape[0]]
            for r in REGIONS:
                mask = (seg_lab == r)
                cnt = int(mask.sum().item())
                if cnt == 0:
                    continue
                sub = seg_abs[mask, :]
                sum_abs[idx][r] += sub.sum(0).cpu()
                cur_max = sub.max(0).values.cpu()
                max_abs[idx][r] = torch.maximum(max_abs[idx][r], cur_max)
                active[idx][r] += (sub > ACTIVE_THRESH).float().sum(0).cpu()
                counts[idx][r] += cnt
        return fn

    hooks = [layer.mlp.down_proj.register_forward_hook(make_hook(i)) for i, layer in enumerate(layers)]
    past_kv = None
    pos = 0
    T = full_ids.shape[0]
    try:
        while pos < T:
            end = min(pos + CHUNK, T)
            chunk_ids = full_ids[pos:end].unsqueeze(0).to(DEVICE)
            chunk_off["v"] = pos
            cache_pos = torch.arange(pos, end, device=DEVICE)
            with torch.no_grad(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                out = model(input_ids=chunk_ids, past_key_values=past_kv,
                            use_cache=True, cache_position=cache_pos)
            past_kv = out.past_key_values
            pos = end
            torch.cuda.empty_cache()
    finally:
        for h in hooks:
            h.remove()

    per_layer = []
    for li in range(n_layers):
        d = {}
        for r in REGIONS:
            c = counts[li][r]
            d[f"meanabs_{r}"] = (sum_abs[li][r] / c) if c else None
            d[f"maxabs_{r}"] = max_abs[li][r] if c else None
            d[f"rate_{r}"] = (active[li][r] / c) if c else None
        per_layer.append(d)
    return per_layer, [counts[li] for li in range(n_layers)]


def split_regions(gen_ids, ch_open, ch_close, turn_end):
    """对 assistant 生成段, 用 channel 标记切 thought / response。
    返回长度=len(gen_ids) 的标签: 0=skip(标记/turn) 1=thought 2=response。"""
    labels = [1] * len(gen_ids)  # 默认 thought (generation prompt 已开 thought channel)
    seen_close = False
    for i, t in enumerate(gen_ids):
        if t in (ch_open, ch_close, turn_end):
            labels[i] = 0
            if t == ch_close:
                seen_close = True
            continue
        labels[i] = 2 if seen_close else 1
    return torch.tensor(labels, dtype=torch.long)


def gen_and_capture(model, tok, layers, ch, eos_ids, user_text, tag):
    msgs = [{"role": "user", "content": user_text}]
    pre = tok.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_tensors="pt", return_dict=True, enable_thinking=True,
    )
    prompt_ids = pre["input_ids"][0].tolist()
    span_start = len(prompt_ids)

    print(f"  [{tag}] prompt={span_start} tok, generating (max_new={MAX_NEW})...")
    t0 = time.time()
    with torch.no_grad(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        out = model.generate(
            input_ids=pre["input_ids"].to(DEVICE),
            attention_mask=pre["attention_mask"].to(DEVICE),
            max_new_tokens=MAX_NEW, do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
            eos_token_id=eos_ids, use_cache=True,
        )
    full = out[0].cpu()
    gen_ids = full[span_start:].tolist()
    while gen_ids and gen_ids[-1] in eos_ids:
        gen_ids = gen_ids[:-1]
    gen_text = tok.decode(gen_ids, skip_special_tokens=False)
    print(f"  [{tag}] gen {len(gen_ids)} tok in {time.time()-t0:.0f}s")

    region_labels = split_regions(gen_ids, ch["ch_open"], ch["ch_close"], ch["turn_end"])
    n_th = int((region_labels == 1).sum()); n_re = int((region_labels == 2).sum())
    print(f"  [{tag}] thought={n_th} response={n_re} tok")

    full_ids = torch.tensor(prompt_ids + gen_ids, dtype=torch.long)
    t0 = time.time()
    per_layer, counts = capture(model, layers, full_ids, span_start, region_labels)
    print(f"  [{tag}] capture {time.time()-t0:.0f}s")
    return {
        "tag": tag, "gen_text": gen_text, "n_thought": n_th, "n_response": n_re,
        "per_layer": per_layer, "counts": counts,
    }


def main():
    print("[load] model + tok + census")
    model, tok = C.load_model_and_tok(train=False)
    layers = C.get_layers(model)
    n_layers = len(layers)
    eos_ids = C.get_eos_ids(tok)
    ch = C.channel_ids(tok)
    print(f"  layers={n_layers}  eos={eos_ids}  ch={ch}")

    user_q, correct_a = C.load_qa()
    abduct_prompt = ABDUCT_INSTR.format(q=user_q, a=correct_a)

    # ---- Run 1: 溯因诱导 (Q+A -> 过程) ----
    print(f"\n{'='*70}\n Run 1: 溯因诱导 (Q + 正确答案 -> 补推导过程)\n{'='*70}")
    abduct = gen_and_capture(model, tok, layers, ch, eos_ids, abduct_prompt, "abduct")

    # ---- Run 2: baseline (仅 Q, thinking) ----
    print(f"\n{'='*70}\n Run 2: baseline (仅 Q, thinking) — 对照\n{'='*70}")
    base = gen_and_capture(model, tok, layers, ch, eos_ids, user_q, "baseline")
    base_sig = C.check_signals(base["gen_text"])
    print(f"  baseline 裸跑信号: {base_sig}")

    # ---- 保存 ----
    (C.OUT_DIR / "phaseB1_process.txt").write_text(
        "=== 溯因诱导: 模型补出的推导过程 ===\n" + abduct["gen_text"]
        + "\n\n=== baseline 裸跑 (仅Q) ===\n" + base["gen_text"],
        encoding="utf-8")
    torch.save({
        "abduct": abduct, "baseline": base,
        "n_layers": n_layers, "active_thresh": ACTIVE_THRESH,
        "user_q": user_q, "correct_a": correct_a,
    }, C.OUT_DIR / "phaseB1_bridge.pt")
    print(f"\n[save] {C.OUT_DIR/'phaseB1_bridge.pt'}")
    print(f"[save] {C.OUT_DIR/'phaseB1_process.txt'}")
    print(f"\n下一步: 运行 phaseB2_pool_select.py 筛 bridge 池")


if __name__ == "__main__":
    main()
