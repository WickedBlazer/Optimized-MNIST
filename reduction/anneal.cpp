// deterministic, single-thread heat-bath search on a block quadratic objective
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>
using namespace std;
extern "C" void run(int n, int l, float *c, float *H, float *f, int *x,
                    float *sched, int passes, int seed, int *out) {
  mt19937 gen(seed);
  vector<int> order(n);
  iota(order.begin(), order.end(), 0);
  vector<float> g(n * 10), z(l * n), costs(l);
  vector<double> prob(l);
  int m = n * 10;
  auto inc = [&](int i, const float *a) {
    for (int k = 0; k < 10; k++) {
      auto h = H + (10 * i + k) * m;
      float w = a[k];
      for (int j = 0; j < m; j++)
        g[j] += w * h[j];
    }
  };
  auto reset = [&]() {
    copy(f, f + m, g.begin());
    for (int i = 0; i < n; i++)
      inc(i, c + 10 * x[i]);
  };
  reset();
  for (int i = 0; i < n; i++)
    for (int b = 0; b < l; b++) {
      auto a = c + 10 * b;
      float v = 0;
      for (int k = 0; k < 10; k++)
        for (int t = 0; t < 10; t++)
          v += a[k] * H[(10 * i + k) * m + 10 * i + t] * a[t];
      z[i * l + b] = v * .5f;
    }
  for (int it = 0; it < passes; it++) {
    if (it % 20 == 0)
      reset();
    shuffle(order.begin(), order.end(), gen);
    for (int i : order) {
      auto orig = c + 10 * x[i];
      float d[10];
      for (int k = 0; k < 10; k++) {
        float v = g[i * 10 + k];
        for (int t = 0; t < 10; t++)
          v -= H[(10 * i + k) * m + 10 * i + t] * orig[t];
        d[k] = v;
      }
      for (int b = 0; b < l; b++) {
        float v = z[i * l + b];
        for (int k = 0; k < 10; k++)
          v += d[k] * c[b * 10 + k];
        costs[b] = v;
      }
      int best = min_element(costs.begin(), costs.end()) - costs.begin();
      if (sched[it] > 0) {
        double r = 0, lo = costs[best];
        for (int b = 0; b < l; b++) {
          double diff = (lo - costs[b]) / sched[it];
          if (diff > -22)
            r += exp(diff);
          prob[b] = r;
        }
        best =
            upper_bound(prob.begin(), prob.end(), r * (gen() / 4294967296.)) -
            prob.begin();
      }
      if (x[i] != best) {
        for (int t = 0; t < 10; t++)
          d[t] = c[10 * best + t] - orig[t];
        inc(i, d);
        x[i] = best;
      }
    }
    copy(x, x + n, out + it * n);
  }
}
