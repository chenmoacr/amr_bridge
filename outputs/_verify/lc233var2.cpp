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
    int countDigitTwo(int n) {
        if (n <= 0) return 0;
        int count = 0;
        long long P = 1;
        while (P <= n) {
            long long A = n / (P * 10);
            int D = (n / P) % 10;
            long long B = n % P;
            count += A * P;
            if (D > 2) count += P;
            else if (D == 2) count += B + 1;
            P *= 10;
        }
        return count;
    }
};

long long brute(int n){ long long c=0; for(int x=0;x<=n;++x){int t=x; while(t){ if(t%10==2) c++; t/=10;} } return c; }


int main(){
    for(int n : {0,1,2,9,13,22,100,200,824,1000,12345,99999}) {
        long long got = Solution().countDigitTwo(n); long long exp = brute(n);
        if(got != exp){ printf("VERIFY FAIL n=%d got=%lld exp=%lld\n", n, got, exp); return 1; }
    }
    printf("VERIFY PASS\n");
    return 0;
}
