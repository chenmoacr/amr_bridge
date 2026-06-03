"""
litert_gen — LiteRT-LM int4 GPU 推理 wrapper (per-call `lit run --backend gpu -f`).
~84 tok/s decode, ~3-4s warm/call, int4 base 模型。无状态(每题全新上下文)。
用于: baseline 参考 + 数据收集(模型自己的 CoT)。不反映 delta-SFT(评 trained 仍用 HF)。
"""
import subprocess, os, time
from pathlib import Path

# Optional accelerator. Only the *base*-model paths (baseline eval + self-distill
# data collection) use this; delta-SFT training/eval run on HF Transformers and do
# NOT need LiteRT. Point LITERT_DIR at your LiteRT-LM folder (containing lit.exe and
# the .litertlm model). See README "Optional: LiteRT acceleration".
CWD = os.environ.get("LITERT_DIR", "")
LIT = os.environ.get("LITERT_BIN", os.path.join(CWD, "lit.exe") if CWD else "lit.exe")
MODEL = os.environ.get("LITERT_MODEL", r"litertlm_model\gemma-4-E2B-it.litertlm")

_NOISE = ("INFO:", "WARNING:", "Model \"", "Start chatting", "Exiting.", ">>>", "Benchmark:",
          "Time to first token", "Prefill turn", "Decode turn")


def generate(prompt, timeout=180, tag=""):
    if not CWD:
        raise RuntimeError(
            "LiteRT not configured. Set LITERT_DIR to your LiteRT-LM folder "
            "(with lit.exe + the .litertlm model). LiteRT is an OPTIONAL accelerator "
            "for base-model paths only; delta-SFT training/eval use HF Transformers.")
    fn = os.path.join(CWD, f"_p_{os.getpid()}_{tag}.txt")
    with open(fn, "w", encoding="utf-8") as f:
        f.write(prompt)
    try:
        r = subprocess.run([LIT, "run", MODEL, "--backend", "gpu", "-f", fn],
                           cwd=CWD, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        out = r.stdout or ""
    finally:
        try:
            os.remove(fn)
        except OSError:
            pass
    lines = []
    for l in out.splitlines():
        s = l.strip()
        if any(s.startswith(n) or n in s for n in _NOISE):
            continue
        lines.append(l)
    return "\n".join(lines).strip()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import gsm_common as G
    df = G.load_split("test")
    print("[selftest] 4 GSM8K test problems via LiteRT GPU")
    t0 = time.time()
    for i in range(4):
        r = df.iloc[i]
        gold = G.extract_gold(r["answer"])
        ti = time.time()
        txt = generate(G.make_prompt(r["question"]), tag=str(i))
        pred = G.extract_pred(txt)
        ok = G.answers_match(pred, gold)
        print(f"  [{i}] {time.time()-ti:.1f}s  pred={pred} gold={gold} {'OK' if ok else 'X'}  ntext={len(txt)}")
    print(f"[selftest] total {time.time()-t0:.1f}s for 4")
