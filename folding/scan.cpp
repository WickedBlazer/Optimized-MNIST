#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void one(int N, int d, int m, const double *s, const double *X,
                    const double *delta, const uint8_t *y, int *hits,
                    double *gap) {
  for (int j = 0; j < d; j++) {
    for (int a = 0; a < m; a++) {
      const double *da = delta + (j * m + a) * 10;
      const double *v = X + N * j;
      int good = 0;
      double g = 100;
      for (int i = 0; i < N; i++) {
        const double *p = s + 10 * i;
        double t = p[y[i]] + v[i] * da[y[i]];
        double q = 1000;
        for (int k = 0; k < 10; k++)
          if (k != y[i])
            q = std::min(q, p[k] + v[i] * da[k]);
        good += q > t;
        g = std::min(g, std::abs(q - t));
      }
      hits[j * m + a] = good;
      gap[j * m + a] = g;
    }
  }
}
