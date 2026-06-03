"""gsm_eval_litert — baseline 评测走 LiteRT GPU (int4 base, 完整推理无预算截断, ~6s/题)。
注意: 这是 int4 引擎的参考分; 与 HF bf16 trained 不直接可比(引擎不同)。"""
import os, sys, time, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import gsm_common as G
import litert_gen as L

OUT = Path(os.environ.get("AMR_BRIDGE_OUT", str(Path(__file__).resolve().parent / "outputs")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--tag", default="litert_baseline")
    args = ap.parse_args()
    df = G.load_split("test")
    rows = df.iloc[args.offset:args.offset + args.n]
    print(f"[litert-eval] n={len(rows)}")
    nc = nw = nn = 0
    recs = []
    t0 = time.time()
    for i, (_, r) in enumerate(rows.iterrows()):
        gold = G.extract_gold(r["answer"])
        txt = L.generate(G.make_prompt(r["question"]), tag=str(i))
        pred = G.extract_pred(txt)
        if pred is None: nn += 1; cls = "no_answer"
        elif G.answers_match(pred, gold): nc += 1; cls = "correct"
        else: nw += 1; cls = "wrong"
        recs.append({"i": args.offset + i, "gold": gold, "pred": pred, "cls": cls, "nchars": len(txt)})
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(rows)}  acc={nc/(i+1):.3f}  c={nc} w={nw} n={nn}  ({time.time()-t0:.0f}s)")
    N = len(rows)
    print(f"\n[litert-eval] acc={nc/N:.3f} ({nc}/{N})  wrong={nw} no_answer={nn}  ({time.time()-t0:.0f}s)")
    (OUT / f"gsm_eval_{args.tag}.json").write_text(
        json.dumps({"tag": args.tag, "n": N, "acc": nc/N, "correct": nc, "wrong": nw,
                    "no_answer": nn, "records": recs}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] gsm_eval_{args.tag}.json")


if __name__ == "__main__":
    main()
