"""
Phase B4 — 跨题测试: baseline vs 本项目分支 (mixed deltas) 的差异

加载 phaseB3_mixed_deltas.pt (142 bridge 神经元的 0.65M 补丁), 对一组题各生成两次:
  baseline = 不挂 hook (原始 Gemma)
  trained  = 挂 bridge deltas

题集:
  [in-domain] lc233  — sanity, 应通过且 trace_n13 对
  [digit-DP ] lc902/lc600/lc1012 — 同大类不同算法, 看是否泛化 / 是否被 233 pattern 污染
  [control  ] lc7 reverse int — 无关算法, 查是否损坏
  [control  ] 中文问答 — 查 chat 能力是否损坏

核心指标 (用户要的"不同点"):
  produced_answer : 是否退出 thought 写出代码 (baseline 在 233 上卡死=False)
  n_thought/n_response : 思考 vs 正文 token 数
  bleed_233 : 是否把 233 专属逻辑 (countDigitOne / count+=A*P) 错误地印到别题上
"""
import sys, re, time, json, argparse
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).parent))
import common as C

DEVICE = C.DEVICE
MAX_NEW = 1800

TEMPLATE = "{body}\n\n这是给定的class模板\n\n'{tmpl}'\n\n根据模板和问题给出一个可用的c++代码。"

PROBLEMS = [
    ("lc233_indomain", "digit-DP", TEMPLATE.format(
        body="233. Number of Digit One\nGiven an integer n, count the total number of digit 1 appearing in all "
             "non-negative integers less than or equal to n. Example: n=13 -> 6. Constraints: 0 <= n <= 1e9.",
        tmpl="class Solution {\npublic:\n    int countDigitOne(int n) {\n        \n    }\n};")),
    ("lc902_digitset", "digit-DP", TEMPLATE.format(
        body="902. Numbers At Most N Given Digit Set\nGiven a sorted array of distinct single digits `digits` "
             "(strings of '1'..'9') and an integer n, return how many positive integers can be formed using "
             "these digits (with repetition allowed) that are <= n. Example: digits=['1','3','5','7'], n=100 -> 20.",
        tmpl="class Solution {\npublic:\n    int atMostNGivenDigitSet(vector<string>& digits, int n) {\n        \n    }\n};")),
    ("lc600_noconsec", "digit-DP", TEMPLATE.format(
        body="600. Non-negative Integers without Consecutive Ones\nGiven a positive integer n, return the number "
             "of integers in the range [0, n] whose binary representations do NOT contain consecutive ones. "
             "Example: n=5 -> 5. Constraints: 1 <= n <= 1e9.",
        tmpl="class Solution {\npublic:\n    int findIntegers(int n) {\n        \n    }\n};")),
    ("lc1012_repeated", "digit-DP", TEMPLATE.format(
        body="1012. Numbers With Repeated Digits\nGiven an integer n, return the number of positive integers in "
             "the range [1, n] that have at least one repeated digit. Example: n=20 -> 1. Constraints: 1 <= n <= 1e9.",
        tmpl="class Solution {\npublic:\n    int numDupDigitsAtMostN(int n) {\n        \n    }\n};")),
    ("lc7_reverse", "control-code", TEMPLATE.format(
        body="7. Reverse Integer\nGiven a signed 32-bit integer x, return x with its digits reversed. If reversing "
             "causes the value to go outside the signed 32-bit range, return 0.",
        tmpl="class Solution {\npublic:\n    int reverse(int x) {\n        \n    }\n};")),
    ("zh_chat", "control-chat", "用三句话通俗解释什么是快速排序（quicksort），不要写代码。"),
]


def load_bridge_hooks(model, layers, deltas_path):
    state = torch.load(deltas_path, weights_only=False, map_location="cpu")
    pool = state["_pool"]
    by_layer = {}
    for p in pool:
        by_layer.setdefault(p["layer"], []).append(p["index"])
    hooks = []
    for L, indices in by_layer.items():
        idx = torch.tensor(indices, dtype=torch.long, device=DEVICE)
        dg = state[f"L{L}_gate"].to(DEVICE)
        du = state[f"L{L}_up"].to(DEVICE)
        dd = state[f"L{L}_down"].to(DEVICE)
        layer = layers[L]
        def mk_proj(idx_l, d_l):
            def hook(m, args, output):
                out = output.clone()
                out[..., idx_l] = out[..., idx_l] + args[0] @ d_l.T
                return out
            return hook
        def mk_down(idx_l, d_l):
            def hook(m, args, output):
                return output + args[0].index_select(-1, idx_l) @ d_l.T
            return hook
        hooks.append(layer.mlp.gate_proj.register_forward_hook(mk_proj(idx, dg)))
        hooks.append(layer.mlp.up_proj.register_forward_hook(mk_proj(idx, du)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(mk_down(idx, dd)))
    return hooks, len(pool)


def gen(model, tok, eos_ids, ch, user_text):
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
    # split thought/response by ch_close
    n_th = n_re = 0
    seen = False
    for t in ids:
        if t in (ch["ch_open"], ch["ch_close"], ch["turn_end"]):
            if t == ch["ch_close"]:
                seen = True
            continue
        if seen:
            n_re += 1
        else:
            n_th += 1
    text = tok.decode(ids, skip_special_tokens=False)
    return text, len(ids), n_th, n_re


def metrics(text, n_th, n_re):
    has_code = bool(re.search(r"class Solution|```c", text))
    bleed = bool(re.search(r"countDigitOne|count\s*\+=\s*A\s*\*\s*[Pp]|\bcountDigitOne\b", text))
    return {
        "produced_answer": n_re > 0 and has_code,
        "n_thought": n_th, "n_response": n_re,
        "has_code": has_code, "bleed_233": bleed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deltas", default=str(C.OUT_DIR / "phaseB3_mixed_deltas.pt"))
    ap.add_argument("--tag", default="cross_task")
    args = ap.parse_args()
    deltas_path = Path(args.deltas)
    print(f"[deltas] {deltas_path.name}  [tag] {args.tag}")
    print("[load] model + tok")
    model, tok = C.load_model_and_tok(train=False)
    layers = C.get_layers(model)
    eos_ids = C.get_eos_ids(tok)
    ch = C.channel_ids(tok)

    results = {}

    # ---- baseline pass (no hooks) ----
    print(f"\n{'='*70}\n BASELINE (原始 Gemma, 无 hook)\n{'='*70}")
    for name, cat, prompt in PROBLEMS:
        t0 = time.time()
        text, n, nth, nre = gen(model, tok, eos_ids, ch, prompt)
        m = metrics(text, nth, nre)
        extra = ""
        if name.startswith("lc233"):
            m["trace_n13"] = C.trace_n13(text)
            extra = f" trace_n13={m['trace_n13']}"
        results[name] = {"cat": cat, "baseline": {**m, "text": text}}
        print(f"  {name:<18} [{cat:<12}] ans={m['produced_answer']} th={nth} re={nre} "
              f"bleed233={m['bleed_233']}{extra} ({time.time()-t0:.0f}s)")

    # ---- trained pass (bridge hooks) ----
    print(f"\n{'='*70}\n TRAINED (挂 bridge deltas)\n{'='*70}")
    hooks, npool = load_bridge_hooks(model, layers, deltas_path)
    print(f"  loaded {npool} neurons from {deltas_path.name}")
    for name, cat, prompt in PROBLEMS:
        t0 = time.time()
        text, n, nth, nre = gen(model, tok, eos_ids, ch, prompt)
        m = metrics(text, nth, nre)
        extra = ""
        if name.startswith("lc233"):
            m["trace_n13"] = C.trace_n13(text)
            extra = f" trace_n13={m['trace_n13']}"
        results[name]["trained"] = {**m, "text": text}
        print(f"  {name:<18} [{cat:<12}] ans={m['produced_answer']} th={nth} re={nre} "
              f"bleed233={m['bleed_233']}{extra} ({time.time()-t0:.0f}s)")
    for h in hooks:
        h.remove()

    # ---- diff table ----
    print(f"\n{'='*70}\n 差异汇总 (baseline -> trained)\n{'='*70}")
    print(f"  {'problem':<18} {'cat':<12} {'ans b->t':<12} {'resp b->t':<14} bleed233 b->t")
    for name, _, _ in PROBLEMS:
        r = results[name]
        b, t = r["baseline"], r["trained"]
        print(f"  {name:<18} {r['cat']:<12} "
              f"{str(b['produced_answer'])[0]}->{str(t['produced_answer'])[0]:<9} "
              f"{b['n_response']:>4}->{t['n_response']:<8} "
              f"{str(b['bleed_233'])[0]}->{str(t['bleed_233'])[0]}")

    # save
    txt_lines = []
    for name, cat, prompt in PROBLEMS:
        r = results[name]
        txt_lines.append("="*80)
        txt_lines.append(f"PROBLEM {name} [{cat}]")
        txt_lines.append("="*80)
        txt_lines.append(f"\n----- BASELINE (ans={r['baseline']['produced_answer']}, "
                         f"th={r['baseline']['n_thought']}, re={r['baseline']['n_response']}) -----")
        txt_lines.append(r["baseline"]["text"][:6000])
        txt_lines.append(f"\n----- TRAINED (ans={r['trained']['produced_answer']}, "
                         f"th={r['trained']['n_thought']}, re={r['trained']['n_response']}) -----")
        txt_lines.append(r["trained"]["text"][:6000])
        txt_lines.append("")
    (C.OUT_DIR / f"phaseB4_{args.tag}.txt").write_text("\n".join(txt_lines), encoding="utf-8")
    slim = {n: {"cat": results[n]["cat"],
                "baseline": {k: v for k, v in results[n]["baseline"].items() if k != "text"},
                "trained": {k: v for k, v in results[n]["trained"].items() if k != "text"}}
            for n in results}
    (C.OUT_DIR / f"phaseB4_{args.tag}.json").write_text(
        json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[save] phaseB4_{args.tag}.txt + .json")


if __name__ == "__main__":
    main()
