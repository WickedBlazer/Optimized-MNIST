// One greedy pass over a fixed order of the slots. The readout minimizes scores.
// All 93 candidates are considered at every slot. The table has entries in
// [-1,1], so no letter change can move a rival-to-truth margin by more than
// 4*abs(x_i) when its input is x_i.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
constexpr int alphabet = 93;
constexpr int digits = 10;
using Values = std::array<double, alphabet>;
using Counts = std::array<std::int32_t, alphabet>;
}

extern "C" void sweep(int n, int d, const double* columns,
                      const std::uint8_t* y, const double* dictionary,
                      const std::int32_t* order, std::int32_t* key, double* scores,
                      std::int32_t* counts_at_step) {
    Values gap[digits][digits];
    for (int a = 0; a < digits; ++a)
        for (int b = 0; b < digits; ++b)
            for (int t = 0; t < alphabet; ++t)
                gap[a][b][t] = dictionary[digits*t+b] - dictionary[digits*t+a];

    for (int p = 0; p < d; ++p) {
        int j = order[p];
        int old = key[j];
        auto col = columns + n*j;
        Counts counts{};
        int fixed = 0;
        for (int r = 0; r < n; ++r) {
            auto s = scores + digits*r;
            int a = y[r];
            double x = col[r];
            double allowance = 4 * std::abs(x) + 1e-12;
            bool possible = true, active = false;
            Counts correct;
            for (int b = 0; b < digits; ++b) {
                if (b == a) continue;
                double margin = s[b] - s[a];
                if (margin > allowance) continue;
                if (margin < -allowance) {
                    possible = false;
                    break;
                }
                if (!active) {
                    correct.fill(1);
                    active = true;
                }
                auto& diff = gap[a][b];
                for (int t = 0; t < alphabet; ++t) {
                    double q = margin + x*(diff[t] - diff[old]);
                    correct[t] &= (q > 0 || (q == 0 && a < b));
                }
            }
            if (!possible) continue;
            if (!active) {
                ++fixed;
                continue;
            }
            for (int t = 0; t < alphabet; ++t)
                counts[t] += correct[t];
        }
        int best = old;
        for (int t = 0; t < alphabet; ++t) {
            counts_at_step[p*alphabet+t] = counts[t] + fixed;
            if (counts[t] > counts[best]) best = t;
        }
        if (best != old) {
            for (int r = 0; r < n; ++r)
                for (int k = 0; k < digits; ++k)
                    scores[r*digits+k] += col[r]*(dictionary[digits*best+k]
                                                -dictionary[digits*old+k]);
            key[j] = best;
        }
    }
}
