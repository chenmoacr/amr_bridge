"""
gsm_train — 在收集的 GSM8K SFT 数据上做 minibatch delta-SFT (功能性 cot-active 池)。

池: phase28d census 300 (cot-active, 数学 CoT 路径上)。
样本: prompt(Q+suffix, thinking) -> [thought: cot][response: '#### gold']。
minibatch 梯度累积 (逐样本 backward 省显存)。
"""
import sys, json, time, random, argparse
from pathlib import Path
from collections import defaultdict

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import gsm_common as G
from phaseB3_train_loop import build_thinking, make_hooks, sft_loss, probe_kw_helper

LR = 5e-4
EPOCHS = 3
BATCH = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="gsm")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--pool", choices=["census"], default="census")
    ap.add_argument("--data", default="gsm_sft_data.json")
    args = ap.parse_args()

    sft = json.loads((C.OUT_DIR / args.data).read_text(encoding="utf-8"))
    pairs = sft["data"]
    print(f"[data] {args.data}: {len(pairs)} pairs ({ {k: sft.get(k) for k in ('star','gold','self','teacher') if k in sft} })")

    # census cot-active 池 (300, 来自 assets/census_pool.json)
    pool = C.load_census_pool()
    by_layer = defaultdict(list)
    for p in pool:
        by_layer[p["layer"]].append(p["index"])
    print(f"[pool] census {len(pool)} 神经元")

    model, tok = C.load_model_and_tok(train=True)
    layers = C.get_layers(model)
    hidden = model.config.text_config.hidden_size
    ch = C.channel_ids(tok)

    # 预构造样本 (CPU token list + span)
    samples = []
    for d in pairs:
        ids_t, span = build_thinking(tok, ch, G.make_prompt(d["q"]), d["cot"], f"#### {d['gold']}")
        samples.append((ids_t.cpu().tolist()[0], span))
    print(f"[samples] {len(samples)} built; mean_len={sum(len(s[0]) for s in samples)//len(samples)}")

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

    kw, _ = probe_kw_helper(model, torch.tensor([samples[0][0]], device=C.DEVICE), samples[0][1])

    params = [p for L in deltas for p in deltas[L].parameters()]
    optim = torch.optim.AdamW(params, lr=LR)
    n_steps = args.epochs * ((len(samples) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=n_steps, eta_min=1e-6)

    model.train()
    idx = list(range(len(samples)))
    t0 = time.time()
    step = 0
    for ep in range(args.epochs):
        random.shuffle(idx)
        for b in range(0, len(idx), BATCH):
            optim.zero_grad(set_to_none=True)
            batch = idx[b:b + BATCH]
            tot = 0.0
            for si in batch:
                ids_list, span = samples[si]
                ids_t = torch.tensor([ids_list], device=C.DEVICE)
                K = len(ids_list) - span + 1
                loss = sft_loss(model, ids_t, span, kw, K) / len(batch)
                loss.backward()
                tot += loss.item()
                del loss, ids_t
                torch.cuda.empty_cache()
            optim.step(); sched.step(); step += 1
            if step % 10 == 0 or step == 1:
                print(f"  ep{ep} step {step}/{n_steps}  loss={tot:.4f}  ({time.time()-t0:.0f}s)")

    for h in hooks:
        h.remove()
    ds = {f"L{L}_{k}": v.detach().cpu() for L in deltas for k, v in deltas[L].items()}
    ds["_pool"] = pool
    torch.save(ds, C.OUT_DIR / f"gsm_deltas_{args.tag}.pt")
    print(f"\n[done] {time.time()-t0:.0f}s  [save] gsm_deltas_{args.tag}.pt")


if __name__ == "__main__":
    main()
