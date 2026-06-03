"""回测第二步: Q + 正确过程 -> 答案 的成功率 (测试集 n=80, LiteRT GPU)。
对照 raw Q->answer(=0.9125)。重点看之前 9 道错题给了正确过程能否救回。"""
import os, sys, re, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import gsm_common as G
import litert_gen as L

OUT = Path(os.environ.get("AMR_BRIDGE_OUT", str(Path(__file__).resolve().parent / "outputs")))
WRONG = {5, 6, 7, 8, 12, 20, 37, 62, 75}  # 之前 base/R2 错过的并集


def clean_process(answer):
    s = re.sub(r"<<[^>]*>>", "", answer)
    s = re.sub(r"####.*$", "", s, flags=re.DOTALL)
    return s.strip()


def main():
    df = G.load_split("test")
    rows = df.iloc[0:80]
    print("[backtest] Q + gold-process -> answer, n=80")
    nc = nw = 0
    wrong_now = []
    saved_wrong = []
    t0 = time.time()
    for i, (_, r) in enumerate(rows.iterrows()):
        q, a = r["question"], r["answer"]
        gold = G.extract_gold(a)
        proc = clean_process(a)
        prompt = (f"{q}\n\nHere is the correct step-by-step reasoning:\n{proc}\n\n"
                  f"Using ONLY this reasoning, state the final answer as: #### <number>")
        txt = L.generate(prompt, tag=str(i))
        pred = G.extract_pred(txt)
        ok = G.answers_match(pred, gold)
        if ok:
            nc += 1
            if i in WRONG:
                saved_wrong.append(i)
        else:
            nw += 1
            wrong_now.append((i, gold, pred))
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/80  pass={nc/(i+1):.3f}  ({time.time()-t0:.0f}s)")
    N = len(rows)
    print(f"\n[backtest] Q+process->answer pass = {nc/N:.3f} ({nc}/{N})")
    print(f"  对照 raw Q->answer (LiteRT full-gen) = 0.9125")
    print(f"  之前错的 9 道里, 给正确过程后救回: {sorted(saved_wrong)} ({len(saved_wrong)}/9)")
    print(f"  仍然失败的题: {wrong_now}")
    (OUT / "gsm_backtest.json").write_text(json.dumps(
        {"pass": nc/N, "correct": nc, "n": N, "saved_wrong": sorted(saved_wrong),
         "still_wrong": wrong_now}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[save] gsm_backtest.json")


if __name__ == "__main__":
    main()
