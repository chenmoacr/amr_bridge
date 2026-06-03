"""找错题 + 重生成推理以定位出错步骤。"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import gsm_common as G
import litert_gen as L

OUT = Path(os.environ.get("AMR_BRIDGE_OUT", str(Path(__file__).resolve().parent / "outputs")))


def wrong_set(tag):
    j = json.loads((OUT / f"gsm_eval_{tag}.json").read_text(encoding="utf-8"))
    return {r["i"]: (r["gold"], r["pred"]) for r in j["records"] if r["cls"] == "wrong"}


def main():
    lb = wrong_set("litert_baseline")
    r2 = wrong_set("trained_r2_1024")
    print(f"LiteRT-baseline wrong: {sorted(lb)}")
    print(f"R2@1024 wrong:         {sorted(r2)}")
    print(f"两者交集(稳定难题): {sorted(set(lb) & set(r2))}")
    idxs = sorted(set(lb) | set(r2))
    print(f"并集 {len(idxs)} 道, 重生成推理...\n")

    df = G.load_split("test")
    recs = []
    for i in idxs:
        r = df.iloc[i]
        q, gold = r["question"], G.extract_gold(r["answer"])
        txt = L.generate(G.make_prompt(q), tag=str(i))
        pred = G.extract_pred(txt)
        gold_sol = r["answer"]
        recs.append({"i": i, "gold": gold, "pred": pred,
                     "in_lb": i in lb, "in_r2": i in r2,
                     "question": q, "gold_solution": gold_sol, "model_reasoning": txt})
        print("=" * 90)
        print(f"#{i}  gold={gold}  model_pred={pred}  (LiteRT_wrong={i in lb}, R2_wrong={i in r2})")
        print(f"Q: {q}")
        print(f"--- GOLD solution ---\n{gold_sol}")
        print(f"--- MODEL reasoning ---\n{txt[:1800]}")
        print()
    (OUT / "gsm_errors.json").write_text(json.dumps(recs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] gsm_errors.json ({len(recs)} problems)")


if __name__ == "__main__":
    main()
