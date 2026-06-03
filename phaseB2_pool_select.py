"""
Phase B2 — 从 B1 统计里筛 bridge 神经元池 (纯 CPU, 读 phaseB1_bridge.pt)

逻辑:
  对每个神经元 (L, idx):
    a_th = 溯因 run thought 区 mean|act|   (模型有答案脚手架时, 思考阶段的激活)
    a_re = 溯因 run response 区 mean|act|
    b_th = baseline run thought 区 mean|act| (裸跑思考阶段)
  bridge_score = a_th - b_th
    → 模型"补过程"时额外征用、但裸跑思考时不用的神经元 = 缺失的桥

筛选: L∈[15,32], 排除 K=30 anxiety, a_th 达激活下限, 按 bridge_score 降序取 N。
顺带: 验证假设——thought 区 top-active 与 response 区 top-active 的重叠度
      (cot 神经元 vs 正文神经元 是否真不交叉)。

产出: outputs/phaseB2_pool.json
"""
import sys, json
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import common as C

LAYER_RANGE = (15, 32)
N_NEURONS = 300
ACT_FLOOR = 0.5        # a_th 至少这么大才算"参与过程"
TOPK_OVERLAP = 200     # 重叠度统计用的 top-K


def get(per_layer, L, key):
    v = per_layer[L].get(key)
    return v


def main():
    d = torch.load(C.OUT_DIR / "phaseB1_bridge.pt", weights_only=False, map_location="cpu")
    ab = d["abduct"]["per_layer"]
    ba = d["baseline"]["per_layer"]
    n_layers = d["n_layers"]
    exclude = C.k30_exclude()
    print(f"[load] n_layers={n_layers}  exclude(K30)={len(exclude)}")
    print(f"  abduct: thought={d['abduct']['n_thought']} response={d['abduct']['n_response']}")
    print(f"  baseline: thought={d['baseline']['n_thought']} response={d['baseline']['n_response']}")

    # ---- 假设验证: thought vs response top-active 重叠 (溯因 run) ----
    print(f"\n{'='*70}\n 假设检验: CoT 神经元 vs 正文神经元 是否交叉 (溯因 run, L>=15)\n{'='*70}")
    th_pairs, re_pairs = [], []
    for L in range(15, n_layers):
        m1 = get(ab, L, "meanabs_1"); m2 = get(ab, L, "meanabs_2")
        if m1 is not None:
            for i in range(m1.shape[0]):
                th_pairs.append((m1[i].item(), L, i))
        if m2 is not None:
            for i in range(m2.shape[0]):
                re_pairs.append((m2[i].item(), L, i))
    th_pairs.sort(reverse=True); re_pairs.sort(reverse=True)
    th_top = set((L, i) for _, L, i in th_pairs[:TOPK_OVERLAP])
    re_top = set((L, i) for _, L, i in re_pairs[:TOPK_OVERLAP])
    inter = th_top & re_top
    print(f"  top-{TOPK_OVERLAP} thought-active ∩ top-{TOPK_OVERLAP} response-active = {len(inter)} "
          f"({100*len(inter)/max(1,TOPK_OVERLAP):.1f}%)")
    print(f"  → 重叠越低, 越支持'CoT 神经元与正文神经元几乎不交叉'假设")

    # ---- bridge 池筛选 ----
    # B1 教训: 真正的桥不在 thought 区差分 (溯因/baseline 思考激活几乎一样),
    # 而在"答案落地"——baseline 永远停在 thought (response=0), 溯因却写出完整 response。
    # 故 bridge = 参与溯因 RESPONSE 区(答案承诺/写解)的神经元, 用 a_re 主导。
    # score = max(a_th, a_re): 凡是真正参与"补过程"(思考或写答案)的都纳入。
    print(f"\n{'='*70}\n bridge 池筛选 (L∈{LAYER_RANGE}, score=max(a_th,a_re)>={ACT_FLOOR})\n{'='*70}")
    cands = []
    for L in range(LAYER_RANGE[0], LAYER_RANGE[1] + 1):
        a1 = get(ab, L, "meanabs_1"); a2 = get(ab, L, "meanabs_2")
        ar1 = get(ab, L, "rate_1"); ar2 = get(ab, L, "rate_2")
        b1 = get(ba, L, "meanabs_1")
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
            rate_th = ar1[i].item() if ar1 is not None else 0.0
            rate_re = ar2[i].item() if ar2 is not None else 0.0
            cands.append({
                "layer": L, "index": i, "id": f"L{L}#{i}",
                "a_th": a_th, "a_re": a_re, "b_th": b_th,
                "rate_th": rate_th, "rate_re": rate_re,
                "score": score, "resp_lean": a_re - a_th, "bridge": a_th - b_th,
            })
    print(f"  候选 (score>=floor): {len(cands)}")
    # 主排序: response-leaning 优先 (a_re 大于 a_th = 答案承诺神经元), 再按 score
    cands.sort(key=lambda x: (-(x["resp_lean"] > 0), -x["score"]))
    pool = cands[:N_NEURONS]

    from collections import defaultdict
    by_L = defaultdict(list)
    for p in pool:
        by_L[p["layer"]].append(p)
    n_resp_lean = sum(1 for p in pool if p["resp_lean"] > 0)
    print(f"  选 {len(pool)} 个 (response-leaning 优先; 其中 {n_resp_lean} 个 a_re>a_th)。层分布:")
    for L in sorted(by_L):
        ps = by_L[L]
        avg_re = sum(p["a_re"] for p in ps) / len(ps)
        avg_th = sum(p["a_th"] for p in ps) / len(ps)
        print(f"    L{L:02d}: {len(ps):>3}  avg_a_th={avg_th:.2f}  avg_a_re={avg_re:.2f}")
    print(f"\n  top 15 (response-leaning, 答案承诺神经元):")
    for p in pool[:15]:
        print(f"    {p['id']:>10}  a_th={p['a_th']:.2f}  a_re={p['a_re']:.2f}  "
              f"resp_lean={p['resp_lean']:+.2f}  rate_re={p['rate_re']:.2f}")

    out = {
        "pool": pool, "layer_range": LAYER_RANGE, "n_neurons": len(pool),
        "act_floor": ACT_FLOOR,
        "overlap_th_re": {"topk": TOPK_OVERLAP, "intersect": len(inter)},
    }
    (C.OUT_DIR / "phaseB2_pool.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[save] {C.OUT_DIR/'phaseB2_pool.json'}")


if __name__ == "__main__":
    main()
