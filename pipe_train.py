"""
pipe_train — 流水线第 3 步: 在多题的 union bridge 池上联合单样本 mixed-SFT。

用法: pipe_train.py --problems lc233,lc902,lc600
  - 读各题 pipe_pool_<key>.json, union 去重成训练池
  - 每题两样本: abduct([Q+A]->过程) + forward(Q->thought(过程)+response(代码))
  - 梯度累积 (逐样本 backward, 省显存), AdamW + Cosine, MAX_STEPS 步
  - 存 outputs/pipe_deltas_<tag>.pt
"""
import sys, json, time, re, argparse
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import problems as P
from phaseB1_elicit_bridge import ABDUCT_INSTR
from phaseB3_train_loop import build_plain, build_thinking, make_hooks, sft_loss, probe_kw_helper

LR = 5e-4
MAX_STEPS = 110
TEST_EVERY = 55


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", default="lc233,lc902,lc600")
    ap.add_argument("--tag", default="multi")
    args = ap.parse_args()
    keys = args.problems.split(",")
    print(f"[problems] {keys}")

    # union 池
    union = {}
    for key in keys:
        pj = json.loads((C.OUT_DIR / f"pipe_pool_{key}.json").read_text(encoding="utf-8"))
        for p in pj["pool"]:
            union[(p["layer"], p["index"])] = p
    by_layer = defaultdict(list)
    for (L, i) in union:
        by_layer[L].append(i)
    print(f"[union pool] {len(union)} 神经元 (来自 {len(keys)} 题), 层分布: "
          + " ".join(f"L{L}:{len(v)}" for L, v in sorted(by_layer.items())))

    model, tok = C.load_model_and_tok(train=True)
    layers = C.get_layers(model)
    hidden = model.config.text_config.hidden_size
    eos_ids = C.get_eos_ids(tok)
    ch = C.channel_ids(tok)

    # 每题样本
    samples = []  # list of (kind, full_ids, span)
    for key in keys:
        prob = P.PROBLEMS[key]
        q = prob["prompt"]
        code = prob["answer_cpp"].replace("```cpp\n", "").replace("\n```", "").strip()
        proc = prob["process"]
        abd_ids, abd_span = build_plain(tok, ABDUCT_INSTR.format(q=q, a=code), proc, ch["turn_end"])
        fwd_ids, fwd_span = build_thinking(tok, ch, q, proc, code)
        samples.append((f"{key}-abd", abd_ids, abd_span))
        samples.append((f"{key}-fwd", fwd_ids, fwd_span))
        print(f"  {key}: abduct={abd_ids.shape[1]} forward={fwd_ids.shape[1]}")

    deltas, hooks = make_hooks(model, layers, by_layer, hidden)
    n_train = sum(p.numel() for L in deltas for p in deltas[L].parameters())
    print(f"[delta] trainable {n_train/1e6:.2f}M")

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

    kw_cache = {}
    for kind, ids, span in samples:
        kw_cache[kind] = probe_kw_helper(model, ids, span)

    params = [p for L in deltas for p in deltas[L].parameters()]
    optim = torch.optim.AdamW(params, lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=MAX_STEPS, eta_min=1e-6)

    def test_codes():
        model.eval()
        got = {}
        for key in keys:
            msgs = [{"role": "user", "content": P.PROBLEMS[key]["prompt"]}]
            pre = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                          return_tensors="pt", return_dict=True, enable_thinking=True)
            span = pre["input_ids"].shape[1]
            with torch.no_grad(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                out = model.generate(input_ids=pre["input_ids"].to(C.DEVICE),
                                     attention_mask=pre["attention_mask"].to(C.DEVICE),
                                     max_new_tokens=2200, do_sample=False,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id,
                                     eos_token_id=eos_ids, use_cache=True)
            txt = tok.decode(out[0, span:].cpu().tolist(), skip_special_tokens=False)
            got[key] = bool(re.search(r"class Solution", txt))
        model.train()
        return got

    model.train()
    t0 = time.time()
    for step in range(1, MAX_STEPS + 1):
        optim.zero_grad(set_to_none=True)
        total = 0.0
        for kind, ids, span in samples:  # 梯度累积: 逐样本 backward
            kw, K = kw_cache[kind]
            loss = sft_loss(model, ids, span, kw, K)
            loss.backward()
            total += loss.item()
            del loss
            torch.cuda.empty_cache()
        optim.step(); sched.step()
        if step % 10 == 0 or step == 1:
            print(f"  step {step:>3}/{MAX_STEPS}  sum_loss={total:.4f}  ({time.time()-t0:.0f}s)")
        if step % TEST_EVERY == 0:
            got = test_codes()
            print(f"  [test @ {step}] produced code: {got}")

    for h in hooks:
        h.remove()
    delta_state = {f"L{L}_{k}": v.detach().cpu() for L in deltas for k, v in deltas[L].items()}
    delta_state["_pool"] = list(union.values())
    torch.save(delta_state, C.OUT_DIR / f"pipe_deltas_{args.tag}.pt")
    print(f"\n[done] {time.time()-t0:.0f}s  [save] pipe_deltas_{args.tag}.pt")


if __name__ == "__main__":
    main()
