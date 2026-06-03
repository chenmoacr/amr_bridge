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
    int numDupDigitsAtMostN(int n) {
    int s = 0;
    int v = 1;
    while (n / v > 0) {
        s += v;
        v *= 10;
    }
    int[] f(10);
    f[0] = 0; f[1] = 1; f[2] = 2; f[3] = 3; f[4] = 4; f[5] = 5; f[6] = 6; f[7] = 7; f[8] = 8; f[9] = 9;
    int ans = 0;
    int V = 1;
    while (V <= n) {
        int d = (n / V) % 10;
        int s_d = S[d];
        if (s_d > 1) return s - V;
        V *= 10;
    }
    return 0;
};

static bool hasDup(int x){ int seen=0; while(x){ int d=x%10; if(seen&(1<<d)) return true; seen|=(1<<d); x/=10;} return false; }
long long brute(int n){ long long c=0; for(int x=1;x<=n;++x) if(hasDup(x)) c++; return c; }


int main(){
    for(int n : {1,9,11,20,100,1000,10000,100000}) {
        long long got = Solution().numDupDigitsAtMostN(n); long long exp = brute(n);
        if(got != exp){ printf("VERIFY FAIL n=%d got=%lld exp=%lld\n", n, got, exp); return 1; }
    }
    printf("VERIFY PASS\n");
    return 0;
}
