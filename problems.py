"""
amr_bridge 流水线题库。每题:
  prompt      : 给 Gemma 的 user 文本 (题面 + class 模板 + 出代码要求)
  method      : 方法名 (verifier 调用 + 提取用)
  answer_cpp  : 正确参考答案 (溯因诱导/训练时作为 hint 提供给模型)  [仅 train 题需要]
  process     : 正确推导文本 (forward SFT 的 cot 目标)              [仅 train 题需要]
  brute_src   : C++ 暴力参考实现源码 (verifier 编译时对拍用)
  tests       : verifier main 里的测试调用列表 (字符串, 直接拼进 main)
  role        : train | holdout | variant

verifier: includes + 模型生成的 class Solution + brute_src + main(对拍) → clang++ 编译运行。
"""

# ============================ 公共 prompt 模板 ============================
def _p(body, tmpl):
    return f"{body}\n\n这是给定的class模板\n\n'{tmpl}'\n\n根据模板和问题给出一个可用的c++代码。"


# ============================ lc233 (train) ============================
LC233_ANSWER = """```cpp
class Solution {
public:
    int countDigitOne(int n) {
        if (n <= 0) return 0;
        int count = 0;
        long long P = 1;
        while (P <= n) {
            long long A = n / (P * 10);
            int D = (n / P) % 10;
            long long B = n % P;
            count += A * P;
            if (D > 1) count += P;
            else if (D == 1) count += B + 1;
            P *= 10;
        }
        return count;
    }
};
```"""

LC233_PROCESS = """让我用数位 DP 来解这题。关键是逐位统计数字 1 出现的次数。

对每个位权 $P = 1, 10, 100, \\dots$，把 $n$ 分解为三部分：
- $A = n / (P \\times 10)$ —— 前缀
- $D = (n / P) \\bmod 10$ —— 当前位数字
- $B = n \\bmod P$ —— 后缀

当前位上数字 1 的出现次数分两块：
1. 前缀贡献 $A \\times P$。
2. 当前位贡献，看 $D$：$D > 1$ 加 $P$；$D = 1$ 加 $B + 1$；$D = 0$ 加 0。

验证 $n=13$：$P=1$ 得 2，$P=10$ 得 4，合计 6。✓ 每轮 $P \\times 10$（$n$ 不变）直到 $P > n$。"""


# ============================ lc902 (train) ============================
LC902_ANSWER = """```cpp
class Solution {
public:
    int atMostNGivenDigitSet(vector<string>& digits, int n) {
        string s = to_string(n);
        int K = s.size(), D = digits.size();
        int ans = 0;
        // 1. 位数比 K 少的数: 每位 D 种选择
        for (int i = 1; i < K; ++i) {
            int p = 1;
            for (int j = 0; j < i; ++j) p *= D;
            ans += p;
        }
        // 2. 位数等于 K 且 <= n 的数: 逐位
        for (int i = 0; i < K; ++i) {
            bool found = false;
            for (auto& d : digits) {
                if (d[0] < s[i]) {
                    int p = 1;
                    for (int j = 0; j < K - 1 - i; ++j) p *= D;
                    ans += p;
                } else if (d[0] == s[i]) {
                    found = true;
                }
            }
            if (!found) return ans;  // s[i] 不在集合, 后面无法继续匹配前缀
        }
        return ans + 1;  // n 本身也能被表示
    }
};
```"""

LC902_PROCESS = """这是数位计数。设 $s = $ n 的十进制串，长度 $K$，数字集大小 $D$。

分两部分累加可表示且 $\\le n$ 的正整数：
1. **位数 < K**：长度为 $i$ 的数每位有 $D$ 种选择，共 $D^i$ 个，对 $i = 1 \\dots K-1$ 求和。
2. **位数 = K**：从高位到低位逐位匹配前缀。在第 $i$ 位：
   - 对集合里每个**严格小于** $s[i]$ 的数字，剩下 $K-1-i$ 位任意，加 $D^{K-1-i}$。
   - 若 $s[i]$ 恰在集合里，则继续匹配下一位；否则前缀断裂，立即返回当前 $ans$。
3. 若整串都匹配成功（循环走完），说明 $n$ 自身也可表示，最后 $ans + 1$。"""


# ============================ lc600 (train) ============================
LC600_ANSWER = """```cpp
class Solution {
public:
    int findIntegers(int n) {
        int f[32];
        f[0] = 1; f[1] = 2;
        for (int i = 2; i < 32; ++i) f[i] = f[i - 1] + f[i - 2];
        int ans = 0, prev = 0;
        for (int i = 30; i >= 0; --i) {
            if (n & (1 << i)) {
                ans += f[i];
                if (prev == 1) return ans;  // n 自身就含连续 1
                prev = 1;
            } else {
                prev = 0;
            }
        }
        return ans + 1;  // 加上 n 自身
    }
};
```"""

LC600_PROCESS = """这是二进制位上的数位 DP。先预处理 $f[i]$ = 长度 $i$、无连续 1 的合法后缀数：
$f[0]=1, f[1]=2, f[i]=f[i-1]+f[i-2]$（斐波那契）。

从高位到低位扫 $n$ 的二进制位，维护上一位 prev：
- 当前位是 1：把"该位填 0、低 $i$ 位任意合法"的方案数 $f[i]$ 累加（这些都 $< n$）；
  然后若 prev 也是 1，说明 $n$ 自身已经出现连续 1，后续前缀不再合法，立即返回 $ans$；否则 prev 置 1。
- 当前位是 0：prev 置 0。
扫完整串都没遇到连续 1，则 $n$ 自身合法，最后 $ans + 1$。"""


# ============================ brute-force 参考 ============================
BRUTE = {
    "countDigitOne": """
long long brute(int n){ long long c=0; for(int x=0;x<=n;++x){int t=x; if(t==0) continue; while(t){ if(t%10==1) c++; t/=10;} } return c; }
""",
    "countDigitTwo": """
long long brute(int n){ long long c=0; for(int x=0;x<=n;++x){int t=x; while(t){ if(t%10==2) c++; t/=10;} } return c; }
""",
    "atMostNGivenDigitSet": """
long long brute(vector<string>& digits, int n){ set<char> S; for(auto&d:digits) S.insert(d[0]);
  long long c=0; for(int x=1;x<=n;++x){ string s=to_string(x); bool ok=true; for(char ch:s) if(!S.count(ch)){ok=false;break;} if(ok) c++; } return c; }
""",
    "findIntegers": """
static bool noConsec(int x){ int prev=0; while(x){ int b=x&1; if(b&&prev) return false; prev=b; x>>=1;} return true; }
long long brute(int n){ long long c=0; for(int x=0;x<=n;++x) if(noConsec(x)) c++; return c; }
""",
    "findIntegers_1n": """
static bool noConsec(int x){ int prev=0; while(x){ int b=x&1; if(b&&prev) return false; prev=b; x>>=1;} return true; }
long long brute(int n){ long long c=0; for(int x=1;x<=n;++x) if(noConsec(x)) c++; return c; }
""",
    "numDupDigitsAtMostN": """
static bool hasDup(int x){ int seen=0; while(x){ int d=x%10; if(seen&(1<<d)) return true; seen|=(1<<d); x/=10;} return false; }
long long brute(int n){ long long c=0; for(int x=1;x<=n;++x) if(hasDup(x)) c++; return c; }
""",
}


PROBLEMS = {
    # ---------------- 训练题 ----------------
    "lc233": {
        "role": "train", "method": "countDigitOne",
        "prompt": _p("233. Number of Digit One\nGiven an integer n, count the total number of digit 1 appearing "
                     "in all non-negative integers less than or equal to n. Example: n=13 -> 6. 0 <= n <= 1e9.",
                     "class Solution {\npublic:\n    int countDigitOne(int n) {\n        \n    }\n};"),
        "answer_cpp": LC233_ANSWER, "process": LC233_PROCESS,
        "brute_key": "countDigitOne",
        "tests": "for(int n : {0,1,9,10,13,99,100,101,200,824,1000,5000,12345,99999})",
        "call": "Solution().countDigitOne(n)", "brute_call": "brute(n)", "decl": "int n",
    },
    "lc902": {
        "role": "train", "method": "atMostNGivenDigitSet",
        "prompt": _p("902. Numbers At Most N Given Digit Set\nGiven a sorted array `digits` of distinct single "
                     "digit strings ('1'..'9') and an integer n, return how many positive integers can be formed "
                     "using these digits (repetition allowed) that are <= n. Example: digits=['1','3','5','7'], n=100 -> 20.",
                     "class Solution {\npublic:\n    int atMostNGivenDigitSet(vector<string>& digits, int n) {\n        \n    }\n};"),
        "answer_cpp": LC902_ANSWER, "process": LC902_PROCESS,
        "brute_key": "atMostNGivenDigitSet",
        "tests": ('vector<pair<vector<string>,int>> cases = {'
                  '{{"1","3","5","7"},100},{{"1","3","5","7"},1000},{{"1","3","5","7"},13},'
                  '{{"3","4","8"},4},{{"3","4","8"},10},{{"3","4","8"},100000},'
                  '{{"1","4","9"},1000000},{{"5","7","8"},59}};\n'
                  '    for(auto& cs : cases){ auto digits=cs.first; int n=cs.second;'),
        "call": "Solution().atMostNGivenDigitSet(digits, n)", "brute_call": "brute(digits, n)",
        "decl": "vector<string> digits, int n", "is_pair": True,
    },
    "lc600": {
        "role": "train", "method": "findIntegers",
        "prompt": _p("600. Non-negative Integers without Consecutive Ones\nGiven a positive integer n, return the "
                     "number of integers in the range [0, n] whose binary representations do NOT contain "
                     "consecutive ones. Example: n=5 -> 5. 1 <= n <= 1e9.",
                     "class Solution {\npublic:\n    int findIntegers(int n) {\n        \n    }\n};"),
        "answer_cpp": LC600_ANSWER, "process": LC600_PROCESS,
        "brute_key": "findIntegers",
        "tests": "for(int n : {1,2,3,4,5,10,20,100,1000,5000,65535,100000})",
        "call": "Solution().findIntegers(n)", "brute_call": "brute(n)", "decl": "int n",
    },
    # ---------------- held-out ----------------
    "lc1012": {
        "role": "holdout", "method": "numDupDigitsAtMostN",
        "prompt": _p("1012. Numbers With Repeated Digits\nGiven an integer n, return the number of positive "
                     "integers in the range [1, n] that have at least one repeated digit. Example: n=20 -> 1. 1 <= n <= 1e9.",
                     "class Solution {\npublic:\n    int numDupDigitsAtMostN(int n) {\n        \n    }\n};"),
        "brute_key": "numDupDigitsAtMostN",
        "tests": "for(int n : {1,9,11,20,100,1000,10000,100000})",
        "call": "Solution().numDupDigitsAtMostN(n)", "brute_call": "brute(n)", "decl": "int n",
    },
    # ---------------- variants (held-out, 改几个字让答案变) ----------------
    "lc233var2": {  # 数字 1 -> 数字 2
        "role": "variant", "method": "countDigitTwo",
        "prompt": _p("Number of Digit Two\nGiven an integer n, count the total number of digit 2 appearing "
                     "in all non-negative integers less than or equal to n. Example: n=13 -> 2. 0 <= n <= 1e9.",
                     "class Solution {\npublic:\n    int countDigitTwo(int n) {\n        \n    }\n};"),
        "brute_key": "countDigitTwo",
        "tests": "for(int n : {0,1,2,9,13,22,100,200,824,1000,12345,99999})",
        "call": "Solution().countDigitTwo(n)", "brute_call": "brute(n)", "decl": "int n",
    },
    "lc600var": {  # [0,n] -> [1,n]
        "role": "variant", "method": "findIntegers",
        "prompt": _p("Non-negative Integers without Consecutive Ones (variant)\nGiven a positive integer n, "
                     "return the number of integers in the range [1, n] (note: starting from 1, NOT 0) whose "
                     "binary representations do NOT contain consecutive ones. Example: n=5 -> 4. 1 <= n <= 1e9.",
                     "class Solution {\npublic:\n    int findIntegers(int n) {\n        \n    }\n};"),
        "brute_key": "findIntegers_1n",
        "tests": "for(int n : {1,2,3,4,5,10,20,100,1000,5000,65535,100000})",
        "call": "Solution().findIntegers(n)", "brute_call": "brute(n)", "decl": "int n",
    },
}

INCLUDES = """#include <vector>
#include <string>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <climits>
#include <cstdint>
#include <set>
#include <unordered_set>
#include <map>
#include <utility>
using namespace std;
"""


def build_verify_cpp(key, solution_src):
    """拼 includes + 模型 Solution + brute + main(对拍)。返回完整 cpp 源码。"""
    p = PROBLEMS[key]
    brute = BRUTE[p["brute_key"]]
    if p.get("is_pair"):
        loop_open = p["tests"]
        body = (f"        long long got = {p['call']}; long long exp = {p['brute_call']};\n"
                f"        if(got != exp){{ printf(\"VERIFY FAIL n=%d got=%lld exp=%lld\\n\", n, got, exp); return 1; }}\n"
                f"    }}")
    else:
        loop_open = p["tests"] + " {"
        body = (f"        long long got = {p['call']}; long long exp = {p['brute_call']};\n"
                f"        if(got != exp){{ printf(\"VERIFY FAIL n=%d got=%lld exp=%lld\\n\", n, got, exp); return 1; }}\n"
                f"    }}")
    main = f"""
int main(){{
    {loop_open}
{body}
    printf("VERIFY PASS\\n");
    return 0;
}}
"""
    return INCLUDES + "\n" + solution_src + "\n" + brute + "\n" + main
