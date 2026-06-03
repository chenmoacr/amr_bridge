"""
gsm_eval — 在 GSM8K test 子集上评测 (baseline 或挂 deltas)。

输出: 准确率 + 失败拆分 (correct / wrong_answer / no_answer-没收敛).
no_answer 占比高 = 可被'收敛修复'救回的空间大。
"""
import sys, time, json, argparse
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import gsm_common as G

MAX_NEW = 512


def gen(model, tok, eos_ids, user_text, max_new=MAX_NEW):
    msgs = [{"role": "user", "content": user_text}]
    pre = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                  return_tensors="pt", return_dict=True, enable_thinking=True)
    span = pre["input_ids"].shape[1]
    with torch.no_grad(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        out = model.generate(input_ids=pre["input_ids"].to(C.DEVICE),
                             attention_mask=pre["attention_mask"].to(C.DEVICE),
                             max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id,
                             eos_token_id=eos_ids, use_cache=True)
    ids = out[0, span:].cpu().tolist()
    n_gen = len(ids)
    while ids and ids[-1] in eos_ids:
        ids = ids[:-1]
    return tok.decode(ids, skip_special_tokens=False), n_gen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--deltas", default=None)
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--max_new", type=int, default=MAX_NEW)
    args = ap.parse_args()

    df = G.load_split("test")
    rows = df.iloc[args.offset:args.offset + args.n]
    print(f"[eval] {args.tag}  n={len(rows)}  max_new={args.max_new}")

    model, tok = C.load_model_and_tok(train=False)
    layers = C.get_layers(model)
    eos_ids = C.get_eos_ids(tok)

    hooks = []
    if args.deltas:
        from phaseB4_cross_task import load_bridge_hooks
        hooks, npool = load_bridge_hooks(model, layers, Path(args.deltas))
        print(f"[deltas] {Path(args.deltas).name} ({npool} neurons)")

    n_correct = n_wrong = n_noans = 0
    cap_hits = 0
    records = []
    t0 = time.time()
    for i, (_, r) in enumerate(rows.iterrows()):
        q, a = r["question"], r["answer"]
        gold = G.extract_gold(a)
        txt, n_gen = gen(model, tok, eos_ids, G.make_prompt(q), args.max_new)
        pred = G.extract_pred(txt)
        if n_gen >= args.max_new:
            cap_hits += 1
        if pred is None:
            n_noans += 1; cls = "no_answer"
        elif G.answers_match(pred, gold):
            n_correct += 1; cls = "correct"
        else:
            n_wrong += 1; cls = "wrong"
        records.append({"i": args.offset + i, "gold": gold, "pred": pred, "cls": cls, "n_gen": n_gen})
        if (i + 1) % 10 == 0:
            acc = n_correct / (i + 1)
            print(f"  {i+1}/{len(rows)}  acc={acc:.3f}  correct={n_correct} wrong={n_wrong} "
                  f"noans={n_noans} capHit={cap_hits}  ({time.time()-t0:.0f}s)")
    for h in hooks:
        h.remove()

    N = len(rows)
    acc = n_correct / N
    print(f"\n{'='*60}\n {args.tag}: acc={acc:.3f} ({n_correct}/{N})")
    print(f"  correct={n_correct}  wrong={n_wrong}  no_answer={n_noans}  cap_hit={cap_hits}")
    print(f"  → no_answer(没收敛)占 {100*n_noans/N:.0f}%  = 收敛修复可救空间")
    out = {"tag": args.tag, "n": N, "acc": acc, "correct": n_correct,
           "wrong": n_wrong, "no_answer": n_noans, "cap_hit": cap_hits,
           "max_new": args.max_new, "records": records}
    (C.OUT_DIR / f"gsm_eval_{args.tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] gsm_eval_{args.tag}.json")


if __name__ == "__main__":
    main()
