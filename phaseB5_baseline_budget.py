"""
Phase B5 — baseline 大预算对照: max_new=3500, 看 Gemma 是否在 2500-3000 自己结束思考

B4 用 max_new=1800, baseline 在 lc233/600/1012 上 response=0 (卡死)。
本脚本给 3500 预算, 记录 ch_close (thought→response 转换) 出现在第几个 token,
判定"卡死"是真收敛失败还是预算不足。
"""
import sys, time, json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).parent))
import common as C
from phaseB4_cross_task import PROBLEMS, metrics

DEVICE = C.DEVICE
MAX_NEW = 3500
TARGETS = {"lc233_indomain", "lc600_noconsec", "lc1012_repeated"}


def gen_record(model, tok, eos_ids, ch, user_text):
    msgs = [{"role": "user", "content": user_text}]
    pre = tok.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_tensors="pt", return_dict=True, enable_thinking=True,
    )
    span = pre["input_ids"].shape[1]
    with torch.no_grad(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        out = model.generate(
            input_ids=pre["input_ids"].to(DEVICE),
            attention_mask=pre["attention_mask"].to(DEVICE),
            max_new_tokens=MAX_NEW, do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
            eos_token_id=eos_ids, use_cache=True,
        )
    ids = out[0, span:].cpu().tolist()
    while ids and ids[-1] in eos_ids:
        ids = ids[:-1]
    # 找 ch_close 第一次出现 = 思考在第几 token 结束
    close_at = None
    n_th = n_re = 0
    seen = False
    for k, t in enumerate(ids):
        if t in (ch["ch_open"], ch["ch_close"], ch["turn_end"]):
            if t == ch["ch_close"] and not seen:
                close_at = k
                seen = True
            continue
        if seen:
            n_re += 1
        else:
            n_th += 1
    text = tok.decode(ids, skip_special_tokens=False)
    return text, len(ids), n_th, n_re, close_at


def main():
    print("[load] model + tok")
    model, tok = C.load_model_and_tok(train=False)
    eos_ids = C.get_eos_ids(tok)
    ch = C.channel_ids(tok)

    print(f"\n{'='*70}\n BASELINE max_new={MAX_NEW}\n{'='*70}")
    res = {}
    for name, cat, prompt in PROBLEMS:
        if name not in TARGETS:
            continue
        t0 = time.time()
        text, n, nth, nre, close_at = gen_record(model, tok, eos_ids, ch, prompt)
        m = metrics(text, nth, nre)
        tr = C.trace_n13(text) if name.startswith("lc233") else None
        res[name] = {"total": n, "n_thought": nth, "n_response": nre,
                     "thought_closed_at": close_at, "produced_answer": m["produced_answer"],
                     "trace_n13": tr, "text": text}
        conv = f"思考结束@{close_at}" if close_at is not None else "从未结束思考(卡死)"
        print(f"  {name:<18} total={n} th={nth} re={nre} {conv} "
              f"ans={m['produced_answer']} trace={tr} ({time.time()-t0:.0f}s)")

    slim = {k: {kk: vv for kk, vv in v.items() if kk != "text"} for k, v in res.items()}
    (C.OUT_DIR / "phaseB5_baseline_budget.json").write_text(
        json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = []
    for k, v in res.items():
        lines.append("="*80); lines.append(f"{k}  total={v['total']} closed_at={v['thought_closed_at']} "
                     f"ans={v['produced_answer']} trace={v['trace_n13']}"); lines.append("="*80)
        lines.append(v["text"][:9000]); lines.append("")
    (C.OUT_DIR / "phaseB5_baseline_budget.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[save] phaseB5_baseline_budget.json + .txt")


if __name__ == "__main__":
    main()
