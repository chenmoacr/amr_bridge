"""
gsm_collect — STaR 飞轮数据收集 (1 gen/题)。

对每道 train 题: 模型 thinking 生成 CoT, 抽最终答案。
  - 答对  -> 留模型自己的 CoT (self-distill 正例, src=star)
  - 答错/没收敛 -> 用数据集 gold CoT (retrieval rationalization, src=gold)
存 (q, cot, gold, src) 到 outputs/gsm_sft_data.json
"""
import sys, re, time, json, argparse
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import gsm_common as G

MAX_NEW = 512


def clean_gold(answer):
    """去掉 <<calc>> 注释和末尾 '#### N', 得到干净推理文本。"""
    s = re.sub(r"<<[^>]*>>", "", answer)
    s = re.sub(r"####.*$", "", s, flags=re.DOTALL)
    return s.strip()


def split_thought(ids, ch):
    """从生成 ids 取 thought-channel 文本范围 (ch_close 之前)。返回 thought_ids 列表。"""
    th = []
    for t in ids:
        if t in (ch["ch_open"], ch["ch_close"], ch["turn_end"]):
            if t == ch["ch_close"]:
                break
            continue
        th.append(t)
    return th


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
    while ids and ids[-1] in eos_ids:
        ids = ids[:-1]
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max_new", type=int, default=MAX_NEW)
    ap.add_argument("--max_cot_chars", type=int, default=1600)
    args = ap.parse_args()

    df = G.load_split("train")
    rows = df.iloc[args.offset:args.offset + args.n]
    print(f"[collect] n={len(rows)} max_new={args.max_new}")

    model, tok = C.load_model_and_tok(train=False)
    eos_ids = C.get_eos_ids(tok)
    ch = C.channel_ids(tok)

    data = []
    n_star = n_gold = 0
    t0 = time.time()
    for i, (_, r) in enumerate(rows.iterrows()):
        q, a = r["question"], r["answer"]
        gold = G.extract_gold(a)
        ids = gen(model, tok, eos_ids, G.make_prompt(q), args.max_new)
        txt = tok.decode(ids, skip_special_tokens=False)
        pred = G.extract_pred(txt)
        if pred is not None and G.answers_match(pred, gold):
            th_ids = split_thought(ids, ch)
            cot = tok.decode(th_ids, skip_special_tokens=False).strip()
            src = "star"
            n_star += 1
        else:
            cot = clean_gold(a)
            src = "gold"
            n_gold += 1
        cot = cot[:args.max_cot_chars]
        gold_str = str(int(gold)) if gold is not None and gold == int(gold) else str(gold)
        data.append({"q": q, "cot": cot, "gold": gold_str, "src": src})
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(rows)}  star={n_star} gold={n_gold}  ({time.time()-t0:.0f}s)")

    out = {"n": len(data), "star": n_star, "gold": n_gold,
           "offset": args.offset, "data": data}
    (C.OUT_DIR / "gsm_sft_data.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[collect] star(self)={n_star} gold(retrieval)={n_gold}  ({time.time()-t0:.0f}s)")
    print(f"[save] gsm_sft_data.json")


if __name__ == "__main__":
    main()
