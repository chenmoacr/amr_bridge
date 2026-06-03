"""GSM8K 数据/解析层 (本地 parquet)。"""
import os, re, sys
from pathlib import Path
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import pandas as pd

# GSM8K parquet (train/test) — 随仓库附带在 data/gsm8k/main/, 可用 GSM8K_DIR 覆盖。
GSM_DIR = Path(os.environ.get("GSM8K_DIR", str(Path(__file__).resolve().parent / "data" / "gsm8k" / "main")))

# 让答案抽取稳定: 要求模型以 '#### <number>' 收尾 (GSM8K 官方格式)
PROMPT_SUFFIX = ("\n\nSolve this step by step, then give the final numeric answer on its own "
                 "line in exactly this format:\n#### <number>")


def load_split(split):
    df = pd.read_parquet(GSM_DIR / f"{split}-00000-of-00001.parquet")
    return df  # columns: 'question', 'answer'


def norm_num(s):
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").replace("%", "").strip().rstrip(".")
    try:
        v = float(s)
        return v
    except ValueError:
        return None


def extract_gold(answer):
    m = re.search(r"####\s*([\-0-9,\.]+)", answer)
    return norm_num(m.group(1)) if m else None


def extract_pred(text):
    """优先取 '#### N'; 否则取文本里最后一个数字。返回 float 或 None。"""
    m = re.findall(r"####\s*([\-0-9,\.]+)", text)
    if m:
        v = norm_num(m[-1])
        if v is not None:
            return v
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    for s in reversed(nums):
        v = norm_num(s)
        if v is not None:
            return v
    return None


def answers_match(pred, gold):
    if pred is None or gold is None:
        return False
    return abs(pred - gold) < 1e-4


def make_prompt(question):
    return question.strip() + PROMPT_SUFFIX
