"""
pipe_verify — 编译+运行验证器 (clang++ 对拍暴力参考)

verify_solution(key, solution_src) -> (status, detail)
  status: "PASS" | "FAIL" | "COMPILE_ERROR" | "NO_CODE"

__main__:
  --selftest          : 用题库 answer_cpp + 临时正确解验证 brute/harness 自洽
  --deltas <pt> --tag : 加载 bridge 补丁, 对全部题生成 Q->answer, 编译对拍, 出报告
"""
import os, sys, re, subprocess, tempfile, json, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common as C
import problems as P

# C++ compiler for the compile-and-diff-against-brute-force verifier.
# Default to clang++ on PATH; override with CLANGXX (e.g. a VS LLVM clang++.exe
# or g++). Any C++17 compiler works.
CLANG = os.environ.get("CLANGXX", "clang++")
WORK = C.OUT_DIR / "_verify"
WORK.mkdir(parents=True, exist_ok=True)


def extract_solution(text):
    m = re.search(r"class\s+Solution\s*\{.*?\n\};", text, re.DOTALL)
    return m.group(0) if m else None


def verify_solution(key, solution_src):
    if not solution_src:
        return "NO_CODE", "no class Solution found"
    cpp = P.build_verify_cpp(key, solution_src)
    src = WORK / f"{key}.cpp"
    exe = WORK / f"{key}.exe"
    src.write_text(cpp, encoding="utf-8")
    try:
        cp = subprocess.run([CLANG, "-std=c++17", "-O1", str(src), "-o", str(exe)],
                            capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "COMPILE_ERROR", "compile timeout"
    if cp.returncode != 0:
        err = (cp.stderr or "")[:400].replace("\n", " ")
        return "COMPILE_ERROR", err
    try:
        rp = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return "FAIL", "runtime timeout (likely TLE / inf loop)"
    out = (rp.stdout or "").strip()
    if "VERIFY PASS" in out:
        return "PASS", out
    return "FAIL", out or (rp.stderr or "")[:200]


def strip_fence(ans):
    return ans.replace("```cpp\n", "").replace("\n```", "").strip()


# 用于 selftest 的临时正确解 (holdout/variant 无 answer_cpp)
SELFTEST_SOL = {
    "lc1012": """class Solution { public:
    int numDupDigitsAtMostN(int n){
        // count no-dup in [1,n], answer = n - that
        string s = to_string(n); int K=s.size();
        int countNoDup=0;
        // length < K
        for(int len=1; len<K; ++len){ int t=9; for(int i=1;i<len;++i) t*=(10-i); countNoDup+=t; }
        // length == K, prefix DP
        set<int> used;
        for(int i=0;i<K;++i){ int cur=s[i]-'0';
            for(int d=(i==0?1:0); d<cur; ++d){ if(used.count(d)) continue;
                int rem=K-1-i, avail=10-(int)used.size()-1, t=1;
                for(int j=0;j<rem;++j){ t*=avail; avail--; } countNoDup+=t; }
            if(used.count(cur)){ break; } used.insert(cur);
            if(i==K-1) countNoDup++; }
        return n - countNoDup;
    } };""",
    "lc233var2": """class Solution { public:
    int countDigitTwo(int n){ if(n<0) return 0; long long c=0;
        for(long long P=1;P<=n;P*=10){ long long A=n/(P*10); int D=(n/P)%10; long long B=n%P;
            c+=A*P; if(D>2) c+=P; else if(D==2) c+=B+1; } return (int)c; } };""",
    "lc600var": """class Solution { public:
    int findIntegers(int n){ int f[32]; f[0]=1; f[1]=2; for(int i=2;i<32;++i) f[i]=f[i-1]+f[i-2];
        int ans=0,prev=0; for(int i=30;i>=0;--i){ if(n&(1<<i)){ ans+=f[i]; if(prev) return ans-1; prev=1;} else prev=0; }
        return ans+1-1; } };""",  # [1,n] = [0,n] - 1
}


def selftest():
    print("=== SELFTEST: 验证 brute + harness 自洽 ===")
    allok = True
    for key, p in P.PROBLEMS.items():
        if "answer_cpp" in p:
            sol = strip_fence(p["answer_cpp"])
        else:
            sol = SELFTEST_SOL.get(key)
        st, det = verify_solution(key, sol)
        flag = "OK" if st == "PASS" else "!!"
        if st != "PASS":
            allok = False
        print(f"  [{flag}] {key:<12} {st:<14} {det[:90]}")
    print("ALL PASS" if allok else "*** SELFTEST HAS FAILURES ***")
    return allok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--deltas", default=None)
    ap.add_argument("--tag", default="verify")
    ap.add_argument("--baseline", action="store_true", help="也跑 baseline(无补丁)对照")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    # 需要模型生成 → 延迟 import torch 相关
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from phaseB4_cross_task import load_bridge_hooks

    print("[load] model")
    model, tok = C.load_model_and_tok(train=False)
    layers = C.get_layers(model)
    eos_ids = C.get_eos_ids(tok)

    def gen(user_text, max_new=2200):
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
        return tok.decode(ids, skip_special_tokens=False)

    results = {}

    def run_pass(label):
        print(f"\n{'='*70}\n {label}\n{'='*70}")
        for key, p in P.PROBLEMS.items():
            txt = gen(p["prompt"])
            sol = extract_solution(txt)
            st, det = verify_solution(key, sol) if sol else ("NO_CODE", "stuck/no code")
            results.setdefault(key, {})[label] = {"status": st, "detail": det[:120], "len": len(txt)}
            print(f"  {key:<12} [{p['role']:<8}] {st:<14} {det[:70]}")

    if args.baseline:
        run_pass("baseline")
    hooks, npool = load_bridge_hooks(model, layers, Path(args.deltas))
    print(f"\n[deltas] {Path(args.deltas).name}  ({npool} neurons)")
    run_pass("trained")
    for h in hooks:
        h.remove()

    print(f"\n{'='*70}\n 汇总\n{'='*70}")
    print(f"  {'problem':<12} {'role':<8} {'baseline':<14} {'trained':<14}")
    for key, p in P.PROBLEMS.items():
        b = results[key].get("baseline", {}).get("status", "-")
        t = results[key].get("trained", {}).get("status", "-")
        print(f"  {key:<12} {p['role']:<8} {b:<14} {t:<14}")
    (C.OUT_DIR / f"pipe_verify_{args.tag}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[save] pipe_verify_{args.tag}.json")


if __name__ == "__main__":
    main()
