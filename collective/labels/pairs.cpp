// Winner at every ordered pair of printable letters for each input image.
// Assumes the known part of the score excludes both unknown slots.
#include <algorithm>
#include <cstdint>
#include <cmath>

constexpr int nchar=95;
constexpr int nkey=nchar*nchar;

extern "C" void predictions(int n, const double* base, const double* pair,
                            const double* weight, std::uint8_t* out) {
    for (int i=0; i<n; ++i) {
        const auto rest=base+10*i;
        auto dst=out+nkey*i;
        const double x=pair[2*i], y=pair[2*i+1];
        // A rival more than 2*(|x|+|y|) behind can never become best.
        const double bound=*std::min_element(rest,rest+10)+2*(std::abs(x)+std::abs(y))+1e-12;
        int d[10], m=0;
        for (int k=0; k<10; ++k)
            if (rest[k]<=bound) d[m++]=k;
        if (m==1) {
            std::fill(dst,dst+nkey,d[0]);
            continue;
        }
        double col[nchar][10];
        for (int b=0;b<nchar;++b)
            for (int k=0;k<m;++k) col[b][k]=y*weight[10*b+d[k]];
        for (int a=0;a<nchar;++a) {
            double r[10];
            for (int k=0;k<m;++k) r[k]=rest[d[k]]+x*weight[10*a+d[k]];
            for (int b=0;b<nchar;++b) {
                double best=r[0]+col[b][0];
                int which=0;
                for (int k=1;k<m;++k) {
                    double s=r[k]+col[b][k];
                    if (s<best) {
                        which=k;
                        best=s;
                    }
                }
                dst[a*nchar+b]=d[which];
            }
        }
    }
}

// Sum of squared label counts at each image. Dividing by the number of
// remaining hypotheses gives the expected posterior size under uniform prior.
extern "C" void partition_cost(int n, const std::uint8_t* pred, int m, const int* active,
                               int* cost) {
    for (int i=0; i<n; ++i) {
        const auto row=pred+nkey*i;
        int bins[10]={};
        for (int a=0;a<m;++a) ++bins[row[active[a]]];
        int c=0;
        for (int b:bins) c+=b*b;
        cost[i]=c;
    }
}

// The rows arrive in decreasing margin order. Find an isolating pair with
// maximal smaller margin, or exhaust the list. The target bit is cleared.
extern "C" int isolate(int n, const std::uint64_t* sets, const int* count,
                       std::int32_t* pair) {
    constexpr int words=(nkey+63)/64;
    for (int i=0;i<n;++i) {
        const auto u=sets+i*words;
        for (int j=0;j<i;++j) {
            if (count[i]+count[j]>nkey+1) continue;
            const auto v=sets+j*words;
            int k=0;
            while (k<words && !(u[k]&v[k])) ++k;
            if (k==words) {
                pair[0]=j;
                pair[1]=i;
                return 1;
            }
        }
    }
    return 0;
}
