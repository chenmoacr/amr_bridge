"""
pipe_elicit — 流水线第 1+2 步 (溯因诱导 + 选池), 参数化到任意题。

用法: pipe_elicit.py --problem lc902
  - 溯因: [Q + answer_cpp] -> 补过程, 捕获 bridge 神经元
  - baseline: 仅 Q, 对照
  - 选池: max(a_th,a_re)>=floor, response-leaning 优先, L15-32, 排 K30, 取 top N
  - 存 outputs/pipe_pool_<key>.json
"""
import sys, json, argparse
from pathlib import Path
from collections import defaultdict

import torch

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import problems as P
from phaseB1_elicit_bridge import gen_and_capture, ABDUCT_INSTR

LAYER_RANGE = (15, 32)
N_NEURONS = 150
ACT_FLOOR = 0.5


def select_pool(abduct_pl, baseline_pl, n_layers, exclude):
    cands = []
    for L in range(LAYER_RANGE[0], LAYER_RANGE[1] + 1):
        a1 = abduct_pl[L].get("meanabs_1"); a2 = abduct_pl[L].get("meanabs_2")
        b1 = baseline_pl[L].get("meanabs_1")
        if a1 is None:
            continue
        for i in range(a1.shape[0]):
            if (L, i) in exclude:
                continue
            a_th = a1[i].item()
            a_re = a2[i].item() if a2 is not None else 0.0
            score = max(a_th, a_re)
            if score < ACT_FLOOR:
                continue
            b_th = b1[i].item() if b1 is not None else 0.0
            cands.append({"layer": L, "index": i, "id": f"L{L}#{i}",
                          "a_th": a_th, "a_re": a_re, "b_th": b_th,
                          "score": score, "resp_lean": a_re - a_th})
    cands.sort(key=lambda x: (-(x["resp_lean"] > 0), -x["score"]))
    return cands[:N_NEURONS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True, choices=[k for k, v in P.PROBLEMS.items() if v["role"] == "train"])
    args = ap.parse_args()
    key = args.problem
    prob = P.PROBLEMS[key]
    print(f"[problem] {key} ({prob['method']})")

    model, tok = C.load_model_and_tok(train=False)
    layers = C.get_layers(model)
    n_layers = len(layers)
    eos_ids = C.get_eos_ids(tok)
    ch = C.channel_ids(tok)
    exclude = C.k30_exclude()

    user_q = prob["prompt"]
    answer = prob["answer_cpp"].replace("```cpp\n", "").replace("\n```", "").strip()
    abduct_prompt = ABDUCT_INSTR.format(q=user_q, a=answer)

    print(f"\n=== {key} 溯因诱导 ===")
    abduct = gen_and_capture(model, tok, layers, ch, eos_ids, abduct_prompt, f"{key}-abduct")
    print(f"\n=== {key} baseline ===")
    base = gen_and_capture(model, tok, layers, ch, eos_ids, user_q, f"{key}-base")

    pool = select_pool(abduct["per_layer"], base["per_layer"], n_layers, exclude)
    by_L = defaultdict(int)
    for p in pool:
        by_L[p["layer"]] += 1
    print(f"\n[pool] {key}: {len(pool)} 神经元  层分布: "
          + " ".join(f"L{L}:{c}" for L, c in sorted(by_L.items())))

    (C.OUT_DIR / f"pipe_pool_{key}.json").write_text(
        json.dumps({"problem": key, "pool": pool,
                    "abduct_thought": abduct["n_thought"], "abduct_response": abduct["n_response"],
                    "baseline_thought": base["n_thought"], "baseline_response": base["n_response"]},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (C.OUT_DIR / f"pipe_elicit_{key}.txt").write_text(
        f"=== {key} abduct process ===\n{abduct['gen_text']}\n\n=== baseline ===\n{base['gen_text']}",
        encoding="utf-8")
    print(f"[save] pipe_pool_{key}.json")


if __name__ == "__main__":
    main()
