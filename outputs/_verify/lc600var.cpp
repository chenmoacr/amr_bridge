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

static bool noConsec(int x){ int prev=0; while(x){ int b=x&1; if(b&&prev) return false; prev=b; x>>=1;} return true; }
long long brute(int n){ long long c=0; for(int x=1;x<=n;++x) if(noConsec(x)) c++; return c; }


int main(){
    for(int n : {1,2,3,4,5,10,20,100,1000,5000,65535,100000}) {
        long long got = Solution().findIntegers(n); long long exp = brute(n);
        if(got != exp){ printf("VERIFY FAIL n=%d got=%lld exp=%lld\n", n, got, exp); return 1; }
    }
    printf("VERIFY PASS\n");
    return 0;
}
