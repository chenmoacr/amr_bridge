# amr_bridge

**Locating the "reasoning distance" between a question and its answer in
a small LLM — and closing it with single-sample, neuron-targeted
post-training.**

> On hard problems a small model can't answer in one step; it has to
> *think* internally first. `amr_bridge` asks **where that internal step
> lives**. We use **abductive elicitation** (show the model `[Q + the
> correct answer A]` and ask it to *reconstruct the derivation*) to make
> the model expose the "bridge neurons" that carry the reasoning, then
> train *only those neurons* (a few hundred, base weights frozen) until
> the model can go straight from `Q` to `A`. Along the way the project
> turns into an honest case study in **how easy it is to mistake
> "compression" for "capability"** when you evaluate under a fixed token
> budget.

Base model: **Gemma 4 E2B-it** (35-layer decoder; matryoshka MLP, L0–14
dim=6144 / L15–34 dim=12288; 337,920 MLP neurons). All training is
**delta-SFT**: the base weights stay frozen and we only learn small
gate/up/down vector deltas on a hand-selected pool of neurons.

- [English](#english)
- [中文](#中文)
- Sibling project — [`amr_CrabStep`](https://github.com/chenmoacr/amr_CrabStep):
  a general neuron-suppression loop for probing how a behaviour is encoded.

---

## English

### The question

Gemma 4 E2B fails on plenty of multi-step problems (LeetCode digit-DP,
GSM8K word problems) when you run it raw. But the *failure* comes in two
very different shapes, and telling them apart is the whole game:

- **Genuinely can't** — wrong even with unlimited generation budget.
- **Fails to converge** — it *can* do it, but its thinking is verbose and
  gets truncated before it writes the answer.

`amr_bridge` is about locating — and then shortening — that "reasoning
distance." The tool that runs through every part of the project is
**abductive elicitation**: give the model `[Q + correct answer A]` and ask
it to fill in *how that answer is derived*. Because the answer is already
anchored, this is an EASY task, which lets us (i) expose the neurons that
carry the reasoning, and (ii) generate process/CoT training data (this is
exactly STaR-style rationalization).

### Headline findings (stated honestly)

1. **The reasoning distance is in *problem-modeling*, not execution.**
   When we feed the model `Q + a correct reasoning process → answer`, it
   succeeds **100% (80/80 backtest)**. Every error comes from the model
   *generating its own process* (reading/modeling the problem); none from
   executing a correct one.

2. **Single-sample, neuron-targeted SFT really does load a capability** —
   on LeetCode 233, **142 neurons / 0.65M params / 0.042%** of MLP neurons
   make raw Gemma pass (compiler-verified *Accepted*), and it transfers to
   same-method variants.

3. **A fixed tight budget disguises "compression" as "capability."** Our
   GSM8K self-distillation flywheel *looked* like a +0.24 win at a 512-token
   budget (F1) — until a dual-budget control (F2) showed the base model was
   already at 0.85 with ~727 tokens, and our first SFT had **harmed** it
   (collapsed multi-step reasoning to 0.46). Switching the training target
   from *terse gold* to *complete correct CoT* (F3) gave a **real** result:
   300 neurons / 1.38M params (0.089%) lift GSM8K from **0.20 → 0.85 at
   512 tokens** and reach **0.91 at 1024** (the model's own int4 ceiling is
   0.9125). We didn't add a new capability — we recovered the model's
   existing one at **half the budget**, i.e. a genuine efficiency gain.

> **The big takeaway is methodological:** always evaluate at multiple
> budgets, and make your SFT target *complete and correct* — a terse target
> teaches a small model to skip steps and actively damages it.

### What's in the repo

```
amr_bridge/
├── README.md                 ← this file
├── amr_bridge_paper.md        ← paper-style archive (abstract / I–V / discussion / limits)
├── REPORT.md                  ← run-log archive (every phase B1–F3, full detail)
├── FINGERPRINT.md             ← SHA-256 of every shipped artefact + repro caveats
├── LICENSE  requirements.txt  .gitignore
│
├── common.py                  ← model load, Gemma channels, census / K=30 helpers, paths (env-overridable)
├── problems.py                ← LeetCode problem bank (Q + correct answer + brute-force reference)
├── gsm_common.py              ← GSM8K parquet loader + answer extraction
├── litert_gen.py              ← OPTIONAL LiteRT int4 GPU base-model wrapper (accelerator)
│
│   # Part I — bridge neurons on LeetCode 233
├── phaseB1_elicit_bridge.py   ← abductive elicitation + capture bridge activations
├── phaseB2_pool_select.py     ← select the 142-neuron bridge pool vs Q-only baseline
├── phaseB3_train_loop.py      ← targeted delta-SFT loop  (--mode abduct|mixed  --pool bridge|census|random)
├── phaseB4_cross_task.py      ← cross-problem transfer test
├── phaseB5_baseline_budget.py ← the honest budget correction (real rescue vs. budget artifact)
│
│   # Part III — reusable pipeline with hard (compile + brute-force) verification
├── pipe_elicit.py  pipe_train.py  pipe_verify.py
│
│   # Part IV — GSM8K STaR self-distillation flywheel (F1 → F2 → F3)
├── gsm_eval.py  gsm_train.py  gsm_collect.py  gsm_collect_r2.py
├── gsm_eval_litert.py  gsm_errors.py  gsm_backtest.py
│
├── assets/                    ← vendored heritage (from chenmoacr/amr_wtf "GHOST")
│   ├── phase20_dead_scan.pt   (per-layer cot/resp census → census pool + baseline ref)
│   ├── phase2_diff.pt         (K=30 RLHF "anxiety" neurons, excluded from training)
│   ├── census_pool.json       (the 300 cot-active functional pool)
│   └── leetcode233_GB01.json  (the LeetCode-233 prompt)
├── data/gsm8k/main/*.parquet  ← GSM8K (Cobbe et al. 2021, MIT) — train 7,473 / test 1,319
└── outputs/                   ← seed results: trained deltas, selected pools, eval JSONs, logs
```

The trained deltas under `outputs/` are the published results; their
SHA-256 are pinned in `FINGERPRINT.md`. The headline GSM8K delta is
`outputs/gsm_deltas_r2.pt`; `gsm_deltas_r1.pt` is kept as the *negative
control* (the terse-gold version that harmed the model).

### Setup

```bash
pip install -r requirements.txt
```

The host model is **not** in this repo. Download Gemma 4 E2B-it from Google
(accept the [Gemma Terms](https://ai.google.dev/gemma/terms)) and point an
env var at it:

```bash
# Linux / macOS
export GEMMA_PATH=/models/gemma-4-E2B-it
```
```powershell
# Windows / PowerShell
$env:GEMMA_PATH = "D:\models\gemma-4-E2B-it"
```

Everything else (the heritage assets, the census pool, GSM8K) ships with
the repo, so the pipeline is self-contained once Gemma is in place. All
paths are env-overridable: `AMR_BRIDGE_OUT`, `AMR_BRIDGE_ASSETS`,
`GSM8K_DIR`, `AMR_BRIDGE_DEVICE` (default `cuda:0`). Requirements: a CUDA
GPU with **≥ 12 GB** VRAM (BF16 training peaks ~10 GB); the experiments ran
on an RTX 3060 12 GB.

> **Windows console note:** every script calls
> `sys.stdout.reconfigure(encoding="utf-8")`; if you still hit GBK errors,
> set `PYTHONIOENCODING=utf-8`.

### Quickstart — reproduce the headline GSM8K numbers

The trained delta and the training data both ship in `outputs/`, so you can
verify the result without any data collection. **Evaluate at both budgets**
— that is the whole point.

```bash
# Baseline — the same model, two budgets (this IS the F2 lesson)
python gsm_eval.py --tag baseline_512  --max_new 512    # ≈ 0.20  (truncated!)
python gsm_eval.py --tag baseline_1024 --max_new 1024   # ≈ 0.85  (its real level)

# Trained (R2 complete-CoT, 300 neurons) — recovers full accuracy at half budget
python gsm_eval.py --deltas outputs/gsm_deltas_r2.pt --tag trained_r2_512  --max_new 512    # ≈ 0.85
python gsm_eval.py --deltas outputs/gsm_deltas_r2.pt --tag trained_r2_1024 --max_new 1024   # ≈ 0.91

# The negative control — terse-gold SFT that HARMED the model
python gsm_eval.py --deltas outputs/gsm_deltas_r1.pt --tag trained_r1_1024 --max_new 1024   # ≈ 0.46
```

Re-train R2 from the shipped data (300-neuron census pool, ~2 min on a 3060):

```bash
python gsm_train.py --tag r2 --data gsm_sft_data_r2.json --epochs 3
# → writes outputs/gsm_deltas_r2.pt
```

### Reproduce Part I — bridge neurons on LeetCode 233

```bash
python phaseB1_elicit_bridge.py     # abductive elicitation; capture bridge activations
python phaseB2_pool_select.py       # → outputs/phaseB2_pool.json  (the 142 bridge neurons)

# The key result: abduct-only FAILS (model leans on the answer in-context);
# mixed (abduct + forward) makes raw Q→A pass.
python phaseB3_train_loop.py --mode abduct --pool bridge   # ✗ loss→0 but Q→A never passes
python phaseB3_train_loop.py --mode mixed  --pool bridge   # ✓ passes ~step 40
# → outputs/phaseB3_mixed_bridge_deltas.pt

# Ablation — bridge(142) vs census(300) vs random(142):
python phaseB3_train_loop.py --mode mixed --pool census
python phaseB3_train_loop.py --mode mixed --pool random --seed 0

# Cross-problem transfer, and the honest budget correction:
python phaseB4_cross_task.py --deltas outputs/phaseB3_mixed_deltas.pt
python phaseB5_baseline_budget.py
```

**What the ablation shows (two-layer conclusion):** the bridge pool and the
census pool are **100% disjoint** yet both pass — so *fitting a single
problem is distributed/redundant* (neuron identity doesn't matter, only
count ~150–300 and mid-late layer position). But a **random** matched pool
overfits and regresses neighbours — so *generalization without regression
requires a functional pool* (any cot/response forward-path pool works;
random doesn't). Abductive elicitation's real value is **parsimony** (142
vs 300) plus directly anchoring "answer-commitment" neurons — not picking
the one true circuit.

### Reproduce Part III — pipeline with hard verification

A parameterized, **compile-and-diff-against-brute-force** version (no
"looks correct"). Needs a C++17 compiler — set `CLANGXX` if `clang++` isn't
on your PATH:

```bash
export CLANGXX=clang++          # or a path to VS LLVM clang++.exe / g++
python pipe_elicit.py --problem lc233
python pipe_elicit.py --problem lc902
python pipe_elicit.py --problem lc600
python pipe_train.py  --problems lc233,lc902,lc600 --tag multi   # union 176 neurons
python pipe_verify.py --deltas outputs/pipe_deltas_multi.pt --baseline
```

Trained problems pass 3/3 (real diff-test); a **same-method 233 variant**
(digit 1→2) passes (it learned the method, not the answer); a fine
perturbation and a new-algorithm holdout fail — the pipeline is a reliable
*per-problem / same-method loader*, not a universal installer.

### Reproduce Part IV — the F1 → F2 → F3 flywheel

The shipped `outputs/gsm_sft_data_r2.json` lets you skip data collection.
To regenerate it (optional), you need the two accelerators below:

```bash
python gsm_collect_r2.py --n 120   # LiteRT base CoT; teacher backfills wrong answers
python gsm_train.py --tag r2 --data gsm_sft_data_r2.json --epochs 3
python gsm_errors.py               # which problems stay wrong (mostly modeling traps)
python gsm_backtest.py             # Q + correct process → answer  ⇒ 100% (80/80)
```

### Optional accelerators

These are **only** used for *base-model* paths (baseline eval + collecting
the model's own CoT). Delta-SFT training and evaluation run entirely on HF
Transformers and need neither.

- **LiteRT int4 GPU** — ~4.6× faster decode than HF bf16, int4 ≈ bf16
  quality. LiteRT-LM is a separate native binary (`lit.exe`), not a pip
  package. Point `LITERT_DIR` at your LiteRT-LM folder (containing
  `lit.exe` + the `.litertlm` model); optionally `LITERT_BIN` / `LITERT_MODEL`.
- **Teacher API (Round-2 only)** — to backfill *complete correct CoTs* for
  problems the base model gets wrong. Any OpenAI-compatible endpoint works;
  configure via env vars and **never hardcode a key**:
  ```bash
  export TEACHER_API_URL=https://api.openai.com/v1/chat/completions
  export TEACHER_API_KEY=sk-...
  export TEACHER_MODEL=gpt-4o-mini       # or deepseek-chat, etc.
  ```

### Lessons (the most transferable part)

1. **Evaluate at multiple budgets.** A fixed tight budget turns "the model
   is verbose" into "the model is wrong," and makes any length-cutting SFT
   look like an improvement. F1's "+0.238" was two budget-starved numbers.
2. **Make the SFT target complete and correct.** Terse gold taught a small
   model to skip steps (net −0.39 at full budget); complete CoT
   (self-distillation satisfies this for free) gave a real efficiency win.
   The *only* variable between the harmful R1 and the good R2 was target
   completeness — not neuron count.
3. **Put process-verification on the generation side.** A "give the process
   → execute it" check is a weak filter here (execution is ~100%); the real
   weakness is whether the model can *generate* the correct process.
4. **"How many neurons changed" ≠ "how much the knowledge occupies."**
   In-domain fitting is a distributed low-rank patch; generalization is what
   actually constrains the pool.

### Limitations (honest boundaries)

- **We did not add a new capability to E2B** — it was already ~0.91 on
  GSM8K; we gained efficiency / reliable convergence, not knowledge.
- **The pipeline is a loader, not a universal installer** — reliable for
  problems it has seen and same-method variants; useless for new algorithms,
  counter-intuitive perturbations, or reading-comprehension traps (the
  stably-wrong GSM8K items are all modeling traps).
- **Weak statistics** — GSM8K eval is n=80, single-seed (±~6 pt); LeetCode
  is mostly single-problem. Treat numbers as order-of-magnitude.
- **Mixed engines** — trained eval uses HF bf16, the LiteRT reference uses
  int4; not strictly comparable (though int4 ≈ bf16 is separately checked).

### Reproducibility

Per-neuron indices depend on the exact Gemma 4 E2B-it snapshot. If the
published neuron lists don't line up with your copy, re-run
`phaseB1_elicit_bridge.py` (or `pipe_elicit.py`) to re-select. All artefact
hashes and full repro caveats are in `FINGERPRINT.md`. For the complete
narrative see `amr_bridge_paper.md` (paper-style) and `REPORT.md` (run-log).

### License & contact

MIT (see `LICENSE`). Gemma weights are **not** redistributed here — download
them from Google under the Gemma Terms of Use. GSM8K is redistributed under
its original MIT license. Contact: IndexGuc &lt;indexguc@gmail.com&gt;.

---

## 中文

### 这个项目在问什么

把 Gemma 4 E2B 裸跑丢给多步推理题(LeetCode 数位 DP、GSM8K 应用题),它常常
失败。但"失败"有两种截然不同的形态,分清楚它们是整件事的关键:

- **真·不会** —— 即使给足生成预算也答错。
- **收敛失败** —— 它*会做*,但思考冗长,在预算内没写完就被截断。

`amr_bridge` 就是要**定位**、进而**缩短**这段"推理距离"。贯穿全项目的工具是
**溯因诱导(abductive elicitation)**:给模型 `[Q + 正确答案 A]`,要求它"补出
这个答案是怎么推导出来的"。答案已锚,这是个 EASY 任务,于是我们可以 (i) 暴露
承担推理的神经元,(ii) 生成过程/CoT 训练数据(这正是 STaR 式的 rationalization)。

整套训练都是 **delta-SFT**:base 权重全程冻结,只在手选的一小撮神经元上学
gate/up/down 向量的 delta。

### 核心结论(诚实陈述)

1. **推理距离落在"问题建模",不在"执行"。** 把 `Q + 正确过程 → 答案` 喂给模型,
   成功率 **100%(回测 80/80)**。所有错误都来自模型*自己生成过程*(读题/建模),
   没有一个来自执行正确过程。
2. **单样本、神经元定向 SFT 确实能"装载"一项能力** —— LeetCode 233 上
   **142 神经元 / 0.65M 参 / 0.042%** 让裸跑 Gemma 通过(编译验证 *Accepted*),
   并能迁移到同法变体。
3. **固定紧预算会把"压缩"伪装成"能力"。** 我们的 GSM8K 自蒸馏飞轮在 512 预算下
   *看起来*提升了 +0.24(F1)—— 直到双预算对照(F2)揭穿:base 用 ~727 token
   本就 0.85,而我们第一版 SFT 反而**损害**了它(把多步推理压成 0.46)。把训练
   目标从 *terse gold* 换成 *完整正确 CoT*(F3)才得到**真**结果:300 神经元 /
   1.38M 参(0.089%)把 GSM8K 从 **512 预算下 0.20 → 0.85**、**1024 下 0.91**
   (模型自身 int4 上限 0.9125)。我们没有增加新能力 —— 而是用**一半预算**取回了
   它本有的能力,即真实的效率提升。

> **最大的收获是方法论**:评测一定要多预算;SFT 的训练目标必须*完整且正确* ——
> terse 目标会教小模型跳步,反而伤害它。

### 仓库结构

见上方英文 "What's in the repo"。`outputs/` 下的训练 deltas 即公开结果,
SHA-256 固定在 `FINGERPRINT.md`。GSM8K 头条 delta 是 `outputs/gsm_deltas_r2.pt`;
`gsm_deltas_r1.pt` 作为**反面对照**保留(那版 terse-gold 损害了模型)。
`assets/` 是从前置项目 chenmoacr/amr_wtf("GHOST")带来的复用资产;
`data/gsm8k/` 是 GSM8K(Cobbe et al. 2021,MIT)。

### 准备环境

```bash
pip install -r requirements.txt
```

宿主模型**不在**本仓库。请从 Google 下载 Gemma 4 E2B-it(接受
[Gemma Terms](https://ai.google.dev/gemma/terms)),并用环境变量指定:

```powershell
$env:GEMMA_PATH = "D:\models\gemma-4-E2B-it"     # Windows
```
```bash
export GEMMA_PATH=/models/gemma-4-E2B-it          # Linux/macOS
```

其余(复用资产、census 池、GSM8K)都随仓库附带,Gemma 就位后流水线即可自包含
运行。所有路径可用环境变量覆盖:`AMR_BRIDGE_OUT` / `AMR_BRIDGE_ASSETS` /
`GSM8K_DIR` / `AMR_BRIDGE_DEVICE`(默认 `cuda:0`)。需要 **≥ 12 GB** 显存的
CUDA GPU(BF16 训练峰值约 10 GB;实验机为 RTX 3060 12 GB)。Windows 控制台若遇
GBK 报错,设 `PYTHONIOENCODING=utf-8`。

### 快速复现 GSM8K 头条数字

训练好的 delta 和训练数据都随 `outputs/` 附带,无需采数即可验证。**两个预算都要测** ——
这正是重点。

```bash
# Baseline —— 同一个模型, 两个预算 (这就是 F2 的教训)
python gsm_eval.py --tag baseline_512  --max_new 512    # ≈ 0.20  (被截断!)
python gsm_eval.py --tag baseline_1024 --max_new 1024   # ≈ 0.85  (它的真实水平)

# Trained (R2 完整 CoT, 300 神经元) —— 半预算取回全精度
python gsm_eval.py --deltas outputs/gsm_deltas_r2.pt --tag trained_r2_512  --max_new 512    # ≈ 0.85
python gsm_eval.py --deltas outputs/gsm_deltas_r2.pt --tag trained_r2_1024 --max_new 1024   # ≈ 0.91

# 反面对照 —— terse-gold SFT 损害了模型
python gsm_eval.py --deltas outputs/gsm_deltas_r1.pt --tag trained_r1_1024 --max_new 1024   # ≈ 0.46
```

用随附数据重训 R2(census 300 池,3060 上约 2 分钟):

```bash
python gsm_train.py --tag r2 --data gsm_sft_data_r2.json --epochs 3   # → outputs/gsm_deltas_r2.pt
```

### 复现 第一部分 —— LeetCode 233 桥接神经元

```bash
python phaseB1_elicit_bridge.py     # 溯因诱导, 捕获 bridge 激活
python phaseB2_pool_select.py       # → outputs/phaseB2_pool.json (142 桥接神经元)

# 关键结论: abduct-only 失败(模型靠上下文里的答案当拐杖); mixed(溯因+前向)才让裸跑 Q→A 通过
python phaseB3_train_loop.py --mode abduct --pool bridge   # ✗ loss→0 但 Q→A 永不通过
python phaseB3_train_loop.py --mode mixed  --pool bridge   # ✓ ~step 40 通过

# 消融: bridge(142) vs census(300) vs random(142)
python phaseB3_train_loop.py --mode mixed --pool census
python phaseB3_train_loop.py --mode mixed --pool random --seed 0

# 跨题迁移 + 诚实的预算修正
python phaseB4_cross_task.py --deltas outputs/phaseB3_mixed_deltas.pt
python phaseB5_baseline_budget.py
```

**消融的两层结论**:bridge 池与 census 池 **100% 不相交**却都能通过 →
*单题拟合是分布式/冗余的*(神经元身份无关,只看数量 ~150–300 + 中后层层位);
但**随机**匹配池会 overfit 并回归近邻 → *泛化+不回归需要功能性选池*(任意
cot/response 前向路径池都行,随机不行)。溯因诱导的真实价值是**省**(142 vs 300)
+ 直接锚"答案承诺"神经元,而非"选出唯一正确电路"。

### 复现 第三部分 —— 带硬验证的流水线

参数化、**编译 + 对拍暴力参考**(非"看起来对")。需要 C++17 编译器,`clang++`
不在 PATH 时设 `CLANGXX`:

```bash
export CLANGXX=clang++          # 或 VS LLVM clang++.exe / g++ 的路径
python pipe_elicit.py --problem lc233
python pipe_elicit.py --problem lc902
python pipe_elicit.py --problem lc600
python pipe_train.py  --problems lc233,lc902,lc600 --tag multi   # union 176 神经元
python pipe_verify.py --deltas outputs/pipe_deltas_multi.pt --baseline
```

训练题 3/3 通过(真对拍);**233 同法变体**(数字 1→2)通过(学到方法非背答案);
细微扰动题与新算法 holdout 失败 —— 流水线是可靠的*按题/同法装载器*,不是通用安装器。

### 复现 第四部分 —— F1 → F2 → F3 飞轮

随附的 `outputs/gsm_sft_data_r2.json` 让你可以跳过采数。若要重新生成(可选),
需要下面两个加速器:

```bash
python gsm_collect_r2.py --n 120   # LiteRT 出 base CoT; 答错题用教师补完整正确 CoT
python gsm_train.py --tag r2 --data gsm_sft_data_r2.json --epochs 3
python gsm_errors.py               # 哪些题仍错(几乎全是建模陷阱)
python gsm_backtest.py             # Q + 正确过程 → 答案 ⇒ 100% (80/80)
```

### 可选加速器

只用于 *base 模型* 路径(baseline 评测 + 收集模型自己的 CoT)。delta-SFT 训练与
评测完全跑在 HF Transformers 上,二者都不需要。

- **LiteRT int4 GPU** —— decode 比 HF bf16 快约 4.6×,int4 ≈ bf16 质量。
  LiteRT-LM 是独立原生二进制(`lit.exe`),非 pip 包。把 `LITERT_DIR` 指向你的
  LiteRT-LM 目录(含 `lit.exe` + `.litertlm` 模型);可选 `LITERT_BIN` / `LITERT_MODEL`。
- **教师 API(仅 Round-2)** —— 给 base 答错的题补*完整正确 CoT*。任意 OpenAI
  兼容端点皆可,用环境变量配置,**切勿把 key 写进代码**:
  ```bash
  export TEACHER_API_URL=https://api.openai.com/v1/chat/completions
  export TEACHER_API_KEY=sk-...
  export TEACHER_MODEL=gpt-4o-mini
  ```

### 教训(最可迁移的部分)

1. **评测要多预算。** 固定紧预算会把"模型啰嗦"变成"模型答错",让任何砍长度的 SFT
   看起来都像提升。F1 的 "+0.238" 是两个被预算饿死的数字。
2. **SFT 目标要完整且正确。** terse gold 教小模型跳步(满预算下净 −0.39);完整 CoT
   (自蒸馏天然满足)才给真效率。损害版 R1 与有效版 R2 的*唯一变量*是目标完整度,
   不是神经元数量。
3. **过程验证应放在生成侧。** "给过程→执行"的检查在此是弱过滤器(执行 ~100%);
   真正的弱点是模型能否*自己生成*正确过程。
4. **"改了多少神经元" ≠ "知识占了多少神经元"。** in-domain 拟合是分布式低秩补丁;
   真正约束选池的是泛化。

### 局限(诚实边界)

- **没给 E2B 增加新能力** —— 它本就 ~0.91 会做 GSM8K;我们得到的是效率/可靠收敛,
  非知识。
- **流水线是"装载器"不是"通用安装器"** —— 对跑过的题/同法变体可靠;对新算法、
  反直觉扰动、阅读理解陷阱无效(稳定错的 GSM8K 题全是建模陷阱)。
- **统计力弱** —— GSM8K 评测 n=80、单 seed(±~6pt);LeetCode 多为单题。数值为
  量级参考。
- **引擎混用** —— trained 评测用 HF bf16,LiteRT 参考用 int4,非严格可比
  (但 int4 ≈ bf16 已另行侧证)。

### 复现性 / 许可 / 联系

每个神经元的 index 依赖具体的 Gemma 4 E2B-it 快照;公开神经元列表对不上时,重跑
`phaseB1_elicit_bridge.py`(或 `pipe_elicit.py`)重新选池。所有产物哈希与复现注意
事项见 `FINGERPRINT.md`;完整叙述见 `amr_bridge_paper.md`(论文式)与 `REPORT.md`
(运行日志式)。

MIT 许可(见 `LICENSE`)。本仓库**不**再分发 Gemma 权重 —— 请按 Gemma Terms of Use
从 Google 下载。GSM8K 以其原始 MIT 许可再分发。联系:IndexGuc &lt;indexguc@gmail.com&gt;。
