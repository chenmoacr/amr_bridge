# amr_bridge — fingerprint

This file fixes the SHA-256 of every published artefact (trained neuron-delta
tensors, the selected bridge pool, vendored heritage assets, and the GSM8K
parquet) so any reader can verify they are reproducing the same setup.

**None of these files contain redistributed Gemma model weights.** The
`*_deltas*.pt` files are tiny dicts of per-neuron gate/up/down vector deltas
(base weights frozen). They **must be combined with a separately downloaded
Gemma 4 E2B-it checkpoint** to run. Gemma 4 E2B-it is governed by Google's
[Gemma Terms of Use](https://ai.google.dev/gemma/terms); accept that license,
download the weights, and point `GEMMA_PATH` at them.

---

## 1. Trained neuron deltas (base frozen, only listed neurons trained)

| File | Pool | Size (B) | SHA-256 |
|------|------|---------:|---------|
| `outputs/phaseB3_mixed_deltas.pt`        | bridge 142 (abductive)   | 1,351,919 | `98D13A33ACB87FF37F3CF818C72097449C8DAFDBD58E33D0466FF70284C56F2F` |
| `outputs/phaseB3_mixed_census_deltas.pt` | census 300 (cot-active)  | 2,801,751 | `9D3CABEC9E7780DAE511DE807CA1A8CD156E3B202E3F765FCAA70226F12400DD` |
| `outputs/phaseB3_mixed_random_deltas.pt` | random 142 (control)     | 1,335,550 | `2F98506ABE8D6FDEA834AC4BCCF36C16E15F0DA9F2DA3B2CBDF96D12FC12F9F1` |
| `outputs/pipe_deltas_multi.pt`           | union 176 (lc233/902/600)| 1,659,225 | `1E172618CCBB736C1DF73CF47C7942CEFDD987C6CAB180956BD27659201AFF84` |
| `outputs/gsm_deltas_r1.pt`               | census 300 (terse gold)  | 2,789,755 | `5DE604E6B3A26985F45D2FDDDC9CA14E94494495375952730ADE0960ADBEFEB7` |
| `outputs/gsm_deltas_r2.pt`               | census 300 (complete CoT)| 2,789,755 | `FCF079FB0DF0599B95CEE6A69FD0C7C21A919D8AD3DFC2D66C967F98BA4AAC6B` |

`gsm_deltas_r2.pt` is the headline result: 300 neurons / 1.38M params (0.089%
of MLP neurons) lifting GSM8K@512 from 0.20 → 0.85. `gsm_deltas_r1.pt` is the
**negative control** (terse-gold target that *harmed* the model) — keep both to
reproduce the F1→F2→F3 story.

## 2. Bridge pool + raw elicitation capture

| File | What | Size (B) | SHA-256 |
|------|------|---------:|---------|
| `outputs/phaseB2_pool.json`  | the 142 selected bridge neurons (L, idx, scores) | 53,739     | `CC5E6CBCCA99323232EF497813D4CB4C94A23D9581788E7A9E44C5AA53C392FF` |
| `outputs/phaseB1_bridge.pt`  | raw per-neuron abduction-vs-baseline activations | 12,276,944 | `881D83013E341365507BB76802DE6B900EBA33514B20AA74CA75FB1F3F8F3764` |
| `outputs/gsm_sft_data_r2.json` | the 115 complete-CoT training pairs (107 self + 8 teacher) | 163,486 | `79CAA790CF7425863FA0714C64FBFA7CD91EB25E3C10C09D17C4166401AD8FBC` |

## 3. Vendored heritage assets (`assets/`, from chenmoacr/amr_wtf "GHOST")

| File | What | Size (B) | SHA-256 |
|------|------|---------:|---------|
| `assets/phase20_dead_scan.pt`   | per-layer cot_max/resp_max census (picks census pool + baseline ref) | 5,447,387 | `DB171A9B1625DCA80337396647E6AB6696E4DB73C5EA81E993644EFE5543B178` |
| `assets/phase2_diff.pt`         | K=30 RLHF "anxiety" neurons (excluded from training) | 2,723,905 | `64951D963558A80E2431F7ED6CB2421ECE757D4CD0BACC33EF392E12AF8D330F` |
| `assets/leetcode233_GB01.json`  | the LeetCode-233 prompt used for the bridge experiment | 22,928 | `166051A4453EA2F834C3D0F94F9EA15EE35DB0A1CC5B5306004EDE344310D55E` |

## 4. GSM8K dataset (`data/gsm8k/`, Cobbe et al. 2021, MIT)

| File | Rows | Size (B) | SHA-256 |
|------|-----:|---------:|---------|
| `data/gsm8k/main/train-00000-of-00001.parquet` | 7,473 | 2,306,545 | `EA82612EA9582142387730C793EB67D3B12849002BC0B7FA6F8EFAFA7351419D` |
| `data/gsm8k/main/test-00000-of-00001.parquet`  | 1,319 | 419,088   | `EE7B8DA9E381DF27B9E3F7758A159AB2BDAA4DBAA910546CBBC47E0CB44E4F59` |

Evaluation is fixed to `test[0:80]`; training data is `train[0:100~120]`.

## 5. Host model (download separately — NOT in this repo)

All deltas were trained against a local Gemma 4 E2B-it snapshot from the
HuggingFace `google/gemma-4-E2B-it` repository (35-layer decoder; matryoshka
MLP L0–14 dim=6144 / L15–34 dim=12288; 337,920 MLP neurons). Newer/older
snapshots may shift per-neuron indices slightly; if the published neuron lists
don't line up, re-run `phaseB1_elicit_bridge.py` to re-select against your copy.

## 6. Reproducibility caveats

1. Same Gemma 4 E2B-it snapshot (per-neuron indices depend on it).
2. Same `torch` / `transformers` versions (see `requirements.txt`;
   experiments used torch 2.11.0+cu126, transformers 5.6.0.dev0).
3. BF16 precision; a CUDA GPU with ≥ 12 GB VRAM (training peaks ~10 GB).
4. Evaluate at **both** 512 and 1024 token budgets — a fixed tight budget
   disguises "compression" as "capability" (this is the central F2 lesson).
5. GSM8K numbers are n=80, single-seed (±~6 pt). Treat as order-of-magnitude.
