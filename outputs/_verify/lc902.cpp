#include <vector>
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

long long brute(vector<string>& digits, int n){ set<char> S; for(auto&d:digits) S.insert(d[0]);
  long long c=0; for(int x=1;x<=n;++x){ string s=to_string(x); bool ok=true; for(char ch:s) if(!S.count(ch)){ok=false;break;} if(ok) c++; } return c; }


int main(){
    vector<pair<vector<string>,int>> cases = {{{"1","3","5","7"},100},{{"1","3","5","7"},1000},{{"1","3","5","7"},13},{{"3","4","8"},4},{{"3","4","8"},10},{{"3","4","8"},100000},{{"1","4","9"},1000000},{{"5","7","8"},59}};
    for(auto& cs : cases){ auto digits=cs.first; int n=cs.second;
        long long got = Solution().atMostNGivenDigitSet(digits, n); long long exp = brute(digits, n);
        if(got != exp){ printf("VERIFY FAIL n=%d got=%lld exp=%lld\n", n, got, exp); return 1; }
    }
    printf("VERIFY PASS\n");
    return 0;
}
