// Accumulate guaranteed losses from one digit pair for every string.
// Inputs are contiguous arrays. Each row of a,b,c contains two slopes
// in grid steps. The caller uses one zero row for a missing third letter.
#include <cassert>

extern "C" void accumulate(int n, int last, int radius, const double* a,
                           const double* b, const double* c, const int* table,
                           int* losses) {
    const int side = 2 * radius + 1;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double x = a[2*i]   + b[2*j]   + radius + 0.5;
            double y = a[2*i+1] + b[2*j+1] + radius + 0.5;
            for (int k = 0; k < last; ++k) {
                const int u = static_cast<int>(x + c[2*k]);
                const int v = static_cast<int>(y + c[2*k+1]);
                assert(u >= 0 && u < side && v >= 0 && v < side);
                *losses++ += table[u * side + v];
            }
        }
    }
}
