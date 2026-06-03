"""
amr_bridge 共享工具：模型加载、tokenizer 助手、census / K=30 排除集、
Gemma channel 包装。从 amr_wtf/probe_GB01.py + phase28d_cot_active_sft.py 抽取。
"""
import os, sys, json
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import torch
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

# ---------- 路径 (env-overridable, self-contained defaults) ----------
HERE = Path(__file__).resolve().parent


def _env_path(var, default):
    v = os.environ.get(var)
    return Path(v) if v else Path(default)


ROOT = HERE
# 宿主模型 — 须单独下载 (Gemma Terms of Use), 用 GEMMA_PATH 指定本机路径。
MODEL_PATH = os.environ.get("GEMMA_PATH", str(HERE / "gemma-4-E2B-it"))

# 复用资产 (heritage from predecessor project amr_wtf) — 已随仓库附带在 assets/。
ASSETS = _env_path("AMR_BRIDGE_ASSETS", HERE / "assets")
QA_PATH = ASSETS / "leetcode233_GB01.json"
SCAN_PT = ASSETS / "phase20_dead_scan.pt"
PHASE2_PT = ASSETS / "phase2_diff.pt"
CENSUS_POOL_JSON = ASSETS / "census_pool.json"  # 300 cot-active 神经元 (functional pool)

OUT_DIR = _env_path("AMR_BRIDGE_OUT", HERE / "outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = os.environ.get("AMR_BRIDGE_DEVICE", "cuda:0")

# Gemma 4 E2B-it 已知正确解（位值分解 P/A/D/B，来自 amr_wtf/REPORT_leetcode233.txt）
CORRECT_CPP = """```cpp
class Solution {
public:
    int countDigitOne(int n) {
        if (n <= 0) return 0;
        int count = 0;
        long long P = 1;
        while (P <= n) {
            long long A = n / (P * 10);   // 前缀
            int D = (n / P) % 10;         // 当前位数字
            long long B = n % P;          // 后缀
            count += A * P;               // 前缀贡献
            if (D > 1) count += P;        // 当前位>1: P 种后缀
            else if (D == 1) count += B + 1;  // 当前位==1: 后缀 0..B
            P *= 10;                      // 移到下一位 (n 不变)
        }
        return count;
    }
};
```"""


# ---------- text helpers ----------
def strip_user_block(query: str) -> str:
    s = query
    if "[用户]" in s:
        s = s.split("[用户]", 1)[1]
    if "[助手]" in s:
        s = s.split("[助手]", 1)[0]
    return s.strip("\n").strip()


def strip_response_prefix(resp: str) -> str:
    s = resp.lstrip("\n")
    for prefix in ("<|channel|>", "<|channel>", "<channel|>", "<channel>"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    return s.lstrip("\n")


def load_qa():
    """返回 (user_query_text, correct_answer_cpp)."""
    data = json.loads(QA_PATH.read_text(encoding="utf-8"))
    user_text = strip_user_block(data["A"][0]["query"])
    # B 变体 response 是 Gemma 在被 rebuilt cot 引导下写对的版本；用我们整理的标准解更干净
    return user_text, CORRECT_CPP


# ---------- tokenizer / model ----------
def get_eos_ids(tok):
    eos = []
    for s in ("<turn|>", "<end_of_turn>"):
        try:
            tid = tok.convert_tokens_to_ids(s)
            if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
                eos.append(tid)
        except Exception:
            pass
    if tok.eos_token_id is not None:
        eos.append(tok.eos_token_id)
    return list({i for i in eos if i is not None})


def channel_ids(tok):
    return {
        "ch_open": tok.convert_tokens_to_ids("<|channel>"),
        "ch_close": tok.convert_tokens_to_ids("<channel|>"),
        "turn_end": tok.convert_tokens_to_ids("<turn|>"),
        "thought": tok.encode("thought", add_special_tokens=False)[0],
        "nl": tok.encode("\n", add_special_tokens=False)[0],
    }


def load_model_and_tok(train=False):
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16,
        device_map=DEVICE, low_cpu_mem_usage=True,
    )
    for attr in ("vision_tower", "audio_tower", "multi_modal_projector",
                 "embed_vision", "embed_audio"):
        if hasattr(model.model, attr):
            setattr(model.model, attr, None)
    if not train:
        model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def get_layers(model):
    return model.model.language_model.layers


# ---------- census / 排除集 ----------
def load_census():
    """phase20 census: per_layer[L]['cot_max' / 'resp_max'] (1-D tensors)."""
    scan = torch.load(SCAN_PT, weights_only=False, map_location="cpu")
    return scan["per_layer"]


def load_census_pool():
    """300 cot-active census 神经元 (list of {'layer','index'}).
    源自 amr_wtf phase28d 的功能性选池, 已抽取为 assets/census_pool.json。
    用于 GSM8K 训练池与 phaseB3 的 census 消融对照。"""
    return json.loads(CENSUS_POOL_JSON.read_text(encoding="utf-8"))["pool"]


def k30_exclude():
    """K=30 RLHF anxiety 神经元 (L, idx) 集合，训练 / 桥接捕获时排除。"""
    p2 = torch.load(PHASE2_PT, weights_only=False, map_location="cpu")
    ex = set()
    for (L, n, _) in p2["top_diff"][:30]:
        ex.add((int(L), int(n)))
    ex.add((23, 1730))  # phase16 跨语言"即将说0"放大器
    return ex


# ---------- C++ 正确性信号 (来自 phase28d) ----------
import re

def check_signals(text):
    return {
        "class Solution":  bool(re.search(r"class Solution", text)),
        "D>1 -> += P":     bool(re.search(r"[Dd]\s*>\s*1[^}\n]{0,80}(\+=|=)\s*P\b|count\s*\+=\s*P\b", text)),
        "D==1":            bool(re.search(r"[Dd]\s*={1,2}\s*1", text)),
        "+= B + 1":        bool(re.search(r"\+=\s*B\s*\+\s*1", text)),
        "P *= 10":         bool(re.search(r"[Pp]\s*\*=\s*10", text)),
        "count += A * P":  bool(re.search(r"\+=\s*A\s*\*\s*[Pp]", text)),
        "n /= 10 (BAD)":   bool(re.search(r"\bn\s*/=\s*10", text)),
    }


def trace_n13(cpp_text):
    """粗略判定：是否含正确解的关键三件套（D>1→+P, D==1→+B+1, P*=10 且无 n/=10）。"""
    s = check_signals(cpp_text)
    return (s["class Solution"] and s["D>1 -> += P"] and s["D==1"]
            and s["+= B + 1"] and s["P *= 10"] and not s["n /= 10 (BAD)"])
