"""
gsm_collect_r2 — Round 2 数据收集 (修 F2: 用完整正确 CoT, 非 terse gold)。

每道 train 题:
  LiteRT GPU 生成模型自己的完整 CoT (~6s)。
  - 答对 -> 留模型自己的完整 CoT (self-distill, 过程自带验证)。
  - 答错 -> 教师 deepseek-v4-flash 出完整正确 CoT;
            过滤①教师答案==gold;过滤②(过程验证)LiteRT 给 Q+CoT 能否导出 gold。
存 gsm_sft_data_r2.json。所有 CoT 都"完整且正确",对照 F1 的 terse gold。
"""
import sys, re, json, time, os, argparse, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import gsm_common as G
import litert_gen as L

OUT = Path(os.environ.get("AMR_BRIDGE_OUT", str(Path(__file__).resolve().parent / "outputs")))

# 教师 API (任意 OpenAI 兼容端点) — 仅 Round-2 收集"答错题的完整正确 CoT"时需要。
# 通过环境变量提供, 不要把真实 key 写进代码:
#   TEACHER_API_URL  (e.g. https://api.openai.com/v1/chat/completions)
#   TEACHER_API_KEY
#   TEACHER_MODEL    (e.g. gpt-4o-mini / deepseek-chat / 任意你能访问的模型)
TEACHER_URL = os.environ.get("TEACHER_API_URL", "")
TEACHER_KEY = os.environ.get("TEACHER_API_KEY", "")
TEACHER_MODEL = os.environ.get("TEACHER_MODEL", "deepseek-chat")


def strip_answer(text):
    """去掉末尾 '#### N' 与多余空白, 留推理主体。"""
    s = re.sub(r"####.*$", "", text, flags=re.DOTALL).strip()
    return s[:2200]


def teacher_cot(q):
    if not TEACHER_URL or not TEACHER_KEY:
        raise RuntimeError(
            "Teacher API not configured. Set TEACHER_API_URL and TEACHER_API_KEY "
            "(any OpenAI-compatible endpoint) to let Round-2 collection backfill "
            "complete-correct CoTs for problems the base model gets wrong.")
    body = json.dumps({"model": TEACHER_MODEL,
                       "messages": [{"role": "user", "content": G.make_prompt(q)}],
                       "max_tokens": 700, "temperature": 0}).encode()
    req = urllib.request.Request(TEACHER_URL, data=body,
                                 headers={"Authorization": "Bearer " + TEACHER_KEY,
                                          "Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=90))
    return r["choices"][0]["message"]["content"]


def verify_process(q, cot, gold):
    """过程验证: 给 Q + 推理(无答案), 看 LiteRT 能否导出 gold。"""
    vp = (f"{q}\n\nA student's step-by-step reasoning:\n{cot}\n\n"
          f"Based ONLY on the reasoning above, state the final answer as: #### <number>")
    out = L.generate(vp, tag="vfy")
    return G.answers_match(G.extract_pred(out), gold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--verify_teacher", action="store_true", default=True)
    args = ap.parse_args()

    df = G.load_split("train")
    rows = df.iloc[args.offset:args.offset + args.n]
    print(f"[collect_r2] n={len(rows)}")

    data = []
    n_self = n_teach = n_drop = 0
    t0 = time.time()
    for i, (_, r) in enumerate(rows.iterrows()):
        q, a = r["question"], r["answer"]
        gold = G.extract_gold(a)
        gold_str = str(int(gold)) if gold == int(gold) else str(gold)
        mtxt = L.generate(G.make_prompt(q), tag=str(i))
        mpred = G.extract_pred(mtxt)
        if mpred is not None and G.answers_match(mpred, gold):
            data.append({"q": q, "cot": strip_answer(mtxt), "gold": gold_str, "src": "self"})
            n_self += 1
        else:
            try:
                ttxt = teacher_cot(q)
            except Exception as e:
                print(f"  [{i}] teacher ERR {repr(e)[:80]}"); n_drop += 1; continue
            tpred = G.extract_pred(ttxt)
            if tpred is None or not G.answers_match(tpred, gold):
                n_drop += 1  # teacher 也答错, 丢
                continue
            cot = strip_answer(ttxt)
            if args.verify_teacher and not verify_process(q, cot, gold):
                n_drop += 1  # 过程不可被模型跟随, 丢
                continue
            data.append({"q": q, "cot": cot, "gold": gold_str, "src": "teacher"})
            n_teach += 1
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(rows)}  self={n_self} teacher={n_teach} drop={n_drop}  ({time.time()-t0:.0f}s)")

    out = {"n": len(data), "self": n_self, "teacher": n_teach, "dropped": n_drop, "data": data}
    (OUT / "gsm_sft_data_r2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    avg_len = sum(len(d["cot"]) for d in data) // max(1, len(data))
    print(f"\n[collect_r2] self={n_self} teacher={n_teach} dropped={n_drop}  avg_cot_chars={avg_len}  ({time.time()-t0:.0f}s)")
    print(f"[save] gsm_sft_data_r2.json")


if __name__ == "__main__":
    main()
