// Count exact successes over permutations of ten realized residuals.
// Highest logit wins, then the smallest digit. Residual donors are indexed,
// so tied values still have distinct permutations.
#include <algorithm>
#include <cstdint>
#include <cstddef>

extern "C" void alignment(std::size_t rows, const double* teacher,
                          const double* residual, const std::uint8_t* truth,
                          std::int32_t* counts) {
    constexpr int K=10;
    for (std::size_t row=0; row<rows; ++row) {
        const double* T=teacher+row*K;
        const double* d=residual+row*K;
        int y=truth[row];
        int all=0;
        // Enlarging the residual assigned to the true digit weakly increases
        // every rival's permitted set of donors before removing that digit.
        double sorted[K];
        std::copy(d,d+K,sorted);
        std::sort(sorted,sorted+K);
        int y_index=int(std::lower_bound(sorted,sorted+K,d[y])-sorted);
        int histogram[K][K]={};
        for (int j=0; j<K; ++j) {
            if (j==y) continue;
            int b=0;
            for (int a=0; a<K; ++a) {
                double true_score=T[y]+sorted[a];
                // Accept equality when the truth wins the tie.
                if (y<j) {
                    while (b<K && T[j]+sorted[b]<=true_score) ++b;
                } else {
                    while (b<K && T[j]+sorted[b]<true_score) ++b;
                }
                int options=b-(a<b);
                ++histogram[a][options];
            }
        }
        for (int a=0; a<K; ++a) {
            int success=1, used=0;
            for (int options=0; options<K && success; ++options) {
                int frequency=histogram[a][options];
                if (frequency>options-used) {
                    success=0;
                } else {
                    for (int k=0;k<frequency;++k) {
                        success*=options-used;
                        ++used;
                    }
                }
            }
            if (a==y_index) counts[2*row+1]=success;
            all+=success;
        }
        counts[2*row]=all;
    }
}
