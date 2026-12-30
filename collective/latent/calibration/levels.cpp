// Necessary integer inequalities, in units of 1/Q. The Python caller checks
// all ranges. Rows H and D include both signs and the all-zero difference.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
using Z = std::int64_t;

// Restrict an integer interval [lo, hi] to |k*t-v| <= r. Only positive
// candidates matter. Products stay below 2^59 under the caller's bounds.
static bool intersect(Z k, Z v, Z r, Z& lo, Z& hi) {
    if (k<0) { k=-k; v=-v; }
    if (k*lo>v+r || k*hi<v-r) return false;
    if (k*lo<v-r) lo=(v-r+k-1)/k;
    if (k*hi>v+r) hi=(v+r)/k;
    return lo<=hi;
}

extern "C" void candidates(int n, const Z* table, const Z* y,
                           Z tolerance, std::uint8_t* seen) {
    const Z N=255*255;
    for (int j=0;j<n;++j) {
        const Z* d=table+9*j;
        int p=0;
        for(int i=1;i<9;++i)
            if(std::abs(d[i])>std::abs(d[p])) p=i;
        for(int l=0;l<n;++l) {
            const Z* h=table+9*l;
            Z lo=1,hi=N;
            bool feasible=true;
            for(int i=0;i<9;++i) {
                if (i==p) continue;
                const Z k=d[p]*h[i]-d[i]*h[p];
                const Z v=(d[p]*y[i]-d[i]*y[p])*N;
                const Z r=(std::abs(d[p])+std::abs(d[i]))*tolerance*N;
                if(!intersect(k,v,r,lo,hi)) { feasible=false;break; }
            }
            if(!feasible) continue;
            for(Z a=1;a*a<=hi;++a) {
                if (a*a<lo) continue;
                Z low=1,high=N;
                bool ok=true;
                for(int i=0;i<9;++i) {
                    const Z v=N*y[i]-a*a*(3*d[i]+h[i]);
                    if(!intersect(2*d[i],v,tolerance*N,low,high)) {ok=false;break;}
                }
                if(ok) for(Z b=1;b*b<=high;++b)
                    if(b*b>=low) seen[256*a+b]=1;
            }
        }
    }
}
