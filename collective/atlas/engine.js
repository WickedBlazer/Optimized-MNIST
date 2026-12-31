// Exact for images with a blank outermost ring. See README.md for the identities.
const range = (n) => Array.from({ length: n }, (_, i) => i);
const N = 28,
  area = N * N,
  pixels = range(area),
  slots = range(54),
  digits = range(10);
const rt = Math.sqrt(3),
  sum = (a) => a.reduce((s, v) => s + v, 0);
const winner = (a) => a.indexOf(Math.min(...a));
const gap = (s, a = 7, b = 3) => s[b] - s[a];
const cols = pixels.map((i) => i % N),
  rows = pixels.map((i) => Math.floor(i / N));
const rim = (x) => x === 0 || x === N - 1;
const measure = pixels.map((i) => ((rim(cols[i]) ? 0.5 : 1) * (rim(rows[i]) ? 0.5 : 1) * 2) / rt);
const vector = (ch) =>
  digits.map((k) => Number(BigInt.asIntN(64, BigInt(ch.charCodeAt(0)) ** BigInt(k + 11))) / 2 ** 63);
const W = Array.from(KEY, vector);
const positions = [36, 37, 38];
const weighted = (features, ids = slots) =>
  digits.map((k) => sum(ids.map((j) => features[j] * W[j][k])));
const dif = (z, i, stride) => {
  const x = stride === 1 ? cols[i] : rows[i];
  return x === 0
    ? z[i + stride] - z[i]
    : x === N - 1
      ? z[i] - z[i - stride]
      : (z[i + stride] - z[i - stride]) / 2;
};
function gradient(z) {
  return [1, N].map((stride) => pixels.map((i) => dif(z, i, stride)));
}
function shifted(x, left) {
  return pixels.map((i) => (cols[i] + left < N ? x[i + left] : 0));
}
function evaluate(I) {
  if (I.length !== area || I.some((v, i) => v !== 0 && (rim(cols[i]) || rim(rows[i]))))
    throw new Error("A blank perimeter is required");
  const [dx, dy] = gradient(I);
  const maps = slots.map(() => new Float64Array(area));
  for (let k = 0; k < 9; k++) {
    const u = Math.floor(k / 3),
      v = k % 3;
    const phase = pixels.map((i) => 2 * Math.PI * ((u * cols[i]) / 54 + (v * rows[i]) / 28));
    const c = phase.map(Math.cos),
      s = phase.map(Math.sin);
    const [cx, cy] = gradient(I.map((x, i) => x * c[i]));
    const [sx, sy] = gradient(I.map((x, i) => x * s[i]));
    for (const i of pixels) {
      const x = dx[i],
        y = dy[i];
      const L = (I[i] * (c[i] * (x - y) - (cx[i] - cy[i]))) / 2;
      const P = -(cx[i] + cy[i]) * (x + y);
      const Q = cx[i] * x - cy[i] * y,
        R = sx[i] * x - sy[i] * y;
      const M = -(sx[i] - sy[i]) * (x - y);
      const z = [
        2 * L + P,
        2 * L - P / 2 - (rt * R) / 2,
        2 * L - P / 2 + (rt * R) / 2,
        Q,
        -Q / 2 - (rt * M) / 2,
        -Q / 2 + (rt * M) / 2,
      ];
      for (let a = 0; a < 6; a++) maps[6 * k + a][i] = measure[i] * z[a];
    }
  }
  const f = maps.map(sum),
    scores = weighted(f),
    group = weighted(f, positions);
  return { I, maps, f, scores, group, parts: threeTerms(I, dx, dy) };
}
// For &zw, separate three fixed column masks from three moving measurements.
// The ink term uses the product of a pixel with its right neighbor.
function threeTerms(I, dx, dy) {
  const [a, b, c] = positions.map((j) => gap(W[j]));
  const r = 2 * (a + b + c),
    p = a - (b + c) / 2,
    d = (rt * (c - b)) / 2;
  const [xx, xy] = gradient(dx),
    [, yy] = gradient(dy);
  const wave = (x) => Math.cos((2 * Math.PI * x) / 27);
  const masks = [
    cols.map((x) => (r / rt) * (wave(x) - wave(x + 1))),
    cols.map((x) => ((-2 * p) / rt) * wave(x)),
    cols.map((x) => ((2 * d) / rt) * Math.sin((2 * Math.PI * x) / 27)),
  ];
  const signals = [
    I.map((v, i) => (cols[i] === 27 ? 0 : v * I[i + 1])),
    I.map((v, i) => -v * (xx[i] + 2 * xy[i] + yy[i])),
    I.map((v, i) => v * (yy[i] - xx[i])),
  ];
  const products = signals.map((m, k) => m.map((v, i) => v * masks[k][i]));
  return { masks, signals, products, totals: products.map(sum) };
}
function combine(reference, move, changeGroup, changeRest) {
  const g = changeGroup ? move : reference,
    r = changeRest ? move : reference;
  return digits.map((k) => r.scores[k] - r.group[k] + g.group[k]);
}
const [seven, three] = RAW.map((I) => I.map((x) => x / 255));
const examples = [seven, three, shifted(three, 1), shifted(three, 2)].map(evaluate);

// Scan a three-pixel stroke. All centers are two pixels or more from a
// support-clipping position. Only three sites have nonzero ink, so evaluate
// the original ink-times-derivatives formula just there, before summation by parts.
const directions = [
  [0, 1],
  [1, 0],
  [1, -1],
  [1, 1],
];
const centers = range(22 * 22).map((i) => N * (3 + Math.floor(i / 22)) + 3 + (i % 22));
function scan(dy, dx) {
  const step = N * dy + dx,
    mid = 13 * N + 13;
  const I = pixels.map((i) => Number(i === mid || Math.abs(i - mid) === step));
  const [ix, iy] = gradient(I),
    [xx, xy] = gradient(ix),
    [, yy] = gradient(iy);
  const readings = centers.map(() => new Float64Array(54));
  for (let k = 0; k < 9; k++) {
    const u = Math.floor(k / 3),
      v = k % 3;
    const phi = pixels.map((i) => 2 * Math.PI * ((u * cols[i]) / 54 + (v * rows[i]) / 28));
    const c = phi.map(Math.cos),
      s = phi.map(Math.sin);
    for (const off of [-step, 0, step]) {
      const i = mid + off,
        l = 2 * (ix[i] - iy[i]),
        p = yy[i] + xx[i] + 2 * xy[i],
        m = yy[i] + xx[i] - 2 * xy[i],
        q = yy[i] - xx[i];
      for (let n = 0; n < centers.length; n++) {
        const a = centers[n] + off,
          co = (c[a] * 2) / rt,
          si = s[a],
          f = readings[n];
        f[6 * k] += co * (l + p);
        f[6 * k + 1] += co * (l - p / 2) - si * q;
        f[6 * k + 2] += co * (l - p / 2) + si * q;
        f[6 * k + 3] += co * q;
        f[6 * k + 4] += (-co * q) / 2 - si * m;
        f[6 * k + 5] += (-co * q) / 2 + si * m;
      }
    }
  }
  return readings;
}
const probes = directions.map(([dy, dx]) => scan(dy, dx));
