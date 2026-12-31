const el = (id) => document.getElementById(id);
const txt = (id, s) => {
  el(id).textContent = s;
};
const fmt = (v, n = 2) => Math.abs(v).toFixed(n);
const signed = (v, n = 2) => (Number(fmt(v, n)) === 0 ? "" : v > 0 ? "+" : "−") + fmt(v, n);
const color = (v) => (Math.abs(v) < 1e-10 ? "muted" : v > 0 ? "a" : "b");
const val = (v, n = 2) => '<span class="' + color(v) + '">' + signed(v, n) + "</span>";
const buttons = (id) => Array.from(el(id).querySelectorAll("button"));
function press(id, k) {
  buttons(id).forEach((b, i) => b.setAttribute("aria-pressed", i === k));
}
function wire(id, k, fn) {
  buttons(id).forEach((b, i) =>
    b.addEventListener("click", () => {
      press(id, i);
      fn(i);
    }),
  );
  press(id, k);
}
const white = [255, 254, 250],
  ink = [21, 46, 52],
  green = [0, 112, 97],
  red = [190, 68, 38];
const blend = (a, b, v) => a.map((x, j) => Math.round((1 - v) * x + v * b[j]));
const scaleMax = (a) => Math.max(1e-10, ...a.map(Math.abs));
function draw(id, im, data = null, style = "ink", scale = 1, between = false) {
  const e = el(id),
    ctx = e.getContext("2d"),
    s = 20;
  e.width = e.height = s * N;
  for (const i of pixels) {
    // A horizontal pair occupies the two half-pixels adjoining its midpoint.
    if (between) {
      for (const half of [0, 1]) {
        const q = i - 1 + half,
          t = cols[i] === 0 && half === 0 ? 0 : data[q] / scale;
        const shade = blend(
          white,
          t > 0 ? green : red,
          style === "mask" ? 0.51 * Math.abs(t) : Math.sqrt(Math.abs(t)),
        );
        const rgb = style === "mask" ? blend(shade, ink, im[i] * 0.86) : shade;
        ctx.fillStyle = "rgb(" + rgb.join(",") + ")";
        ctx.fillRect((cols[i] + half / 2) * s, rows[i] * s, s / 2, s);
      }
      continue;
    }
    let rgb = white;
    if (style === "ink") rgb = blend(white, ink, im[i]);
    else {
      const t = data[i] / scale,
        base = t > 0 ? green : red;
      if (style === "mask") rgb = blend(blend(white, base, 0.51 * Math.abs(t)), ink, im[i] * 0.86);
      else rgb = blend(white, base, Math.sqrt(Math.min(1, Math.abs(t))));
    }
    ctx.fillStyle = "rgb(" + rgb.join(",") + ")";
    ctx.fillRect(cols[i] * s, rows[i] * s, s, s);
  }
  if (style === "ink") {
    ctx.beginPath();
    for (let i = 1; i < N; i++) {
      ctx.moveTo(i * s, 0);
      ctx.lineTo(i * s, e.height);
      ctx.moveTo(0, i * s);
      ctx.lineTo(e.width, i * s);
    }
    ctx.strokeStyle = "rgba(86,102,100,.155)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.setLineDash([7, 6]);
    ctx.strokeStyle = "rgba(97,61,148,.82)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(e.width / 2, 0);
    ctx.lineTo(e.width / 2, e.height);
    ctx.stroke();
  }
}
const original = examples[1],
  moved = examples[3];
const initial = gap(original.scores);
function amount(label, v, total = false) {
  const width = Math.min(100, (100 * Math.abs(v)) / (gap(moved.scores) - initial));
  return (
    '<div class="amount ' +
    (total ? "total" : "") +
    '"><span>' +
    label +
    '</span><div class="bar ' +
    color(v) +
    '"><i style="width:' +
    width +
    '%"></i></div><b>' +
    val(v) +
    "</b></div>"
  );
}
function step(k) {
  const z = examples[1 + k],
    v = gap(z.scores),
    delta = v - initial,
    g = gap(z.group) - gap(original.group);
  txt("aftertitle", ["Unmoved", "One pixel left", "Two pixels left"][k]);
  txt("afterlabel", "Model reads " + winner(z.scores));
  el("afterlabel").className = "prediction " + color(v);
  draw("after", z.I);
  el("leads").innerHTML =
    'At first, <b class="b">3 leads 7 by ' +
    fmt(initial) +
    "</b>. " +
    [
      "The two inputs are identical.",
      'After one pixel, <b class="b">3 still leads 7 by ' + fmt(v) + "</b>.",
      'After two pixels, <b class="a">7 leads 3 by ' + fmt(v) + "</b>.",
    ][k];
  const u = gap(W[1]) * (z.f[1] - original.f[1]);
  el("change").innerHTML =
    amount("<code>u</code> &nbsp; alone", u) +
    amount("<code>&amp;zw</code> &nbsp; together", g) +
    amount("Other 50 slots", delta - g - u) +
    amount("Gain for 7", delta, true);
  el("take").innerHTML = [
    "The dashed line marks the center. Move the drawing left to see the vote change.",
    "<code>u</code> still gives 7 a head start of 61.03. Its contribution stays constant as the ink moves.",
    "The group <code>&amp;zw</code> gives less support to 3. That explains <b>" +
      Math.round((g / delta) * 100) +
      "% of the swing</b>.",
  ][k];
}
function isolate(k) {
  const scores = combine(original, moved, [true, false, true, false][k], [false, true, true, false][k]),
    v = gap(scores);
  txt("hywinner", winner(scores));
  el("hywinner").className = "big " + color(v);
  txt("hylead", winner(scores) + " leads by " + fmt(v) + " over " + (v > 0 ? "3" : "7"));
  txt(
    "hynote",
    [
      "Changing just these three readings flips the answer.",
      "With those three frozen, moving the other 51 leaves the answer at 3.",
      "All 54 readings come from the shifted 3.",
      "All 54 readings come from the original 3.",
    ][k],
  );
}
const sheets = [
  [
    "Side-by-side ink",
    "Take two neighbors in a row. Both must contain ink. A pair on the left favors 7. A pair on the right favors 3.",
  ],
  [
    "Diagonal ridges",
    "Scan diagonally down and right for ink brighter than its surroundings. A ridge near the center favors 3. The same ridge near either side favors 7.",
  ],
  [
    "Horizontal or vertical?",
    "Compare how sharply ink changes across rows and columns. On the left, vertical strokes tend to favor 7. On the right, that preference reverses.",
  ],
];
function stencils(k) {
  txt(
    "modeinfo",
    k === 0
      ? "The background is fixed. The same 3 sits on top, first in its original place and then two pixels left. Colors show the weight for a positive measurement."
      : "Only the weighted measurements are colored. Add each picture’s signed values to get the number below it. Each pair shares a color scale.",
  );
  for (let j = 0; j < 3; j++) {
    const both = [original, moved].map((z) => z.parts),
      totals = both.map((t) => t.totals[j]);
    const data = both.map((t) => (k ? t.products : t.masks)[j]),
      scale = Math.max(...data.map(scaleMax));
    [original, moved].forEach((z, i) =>
      draw("map" + j + i, z.I, data[i], k ? "vote" : "mask", scale, j === 0),
    );
    for (let i = 0; i < 2; i++) el("out" + j + i).innerHTML = val(totals[i]);
    el("delta" + j).innerHTML = val(totals[1] - totals[0]);
  }
}
for (let j = 0; j < 3; j++) {
  const [name, desc] = sheets[j];
  const figs = [0, 1]
    .map(
      (i) =>
        '<figure><canvas id="map' +
        j +
        i +
        '" aria-label="' +
        name +
        (i ? " after the shift" : " before the shift") +
        '"></canvas><figcaption id="out' +
        j +
        i +
        '"></figcaption></figure>',
    )
    .join("");
  el("stencils").insertAdjacentHTML(
    "beforeend",
    '<div class="stencil"><div><h3>' +
      name +
      '</h3><p class="compact">' +
      desc +
      '</p></div><div class="duo">' +
      figs +
      '</div><div><strong class="score" id="delta' +
      j +
      '"></strong><small>Change in 7’s lead</small></div></div>',
  );
}
draw("before", original.I);
wire("step", 2, step);
step(2);
wire("isolate", 0, isolate);
isolate(0);
wire("view", 0, stencils);
stencils(0);

// Each column is a weight vector. Slots are numbered from one in the interface.
let j = 1,
  scope = 0,
  muted = false;
const glyph = (i) => (KEY[i] === " " ? "·" : KEY[i]);
const label = (ids) => ids.map(glyph).join("");
const triple = (j) => range(3).map((i) => 3 * Math.floor(j / 3) + i);
for (let g = 0; g < 18; g++) {
  const row = document.createElement("div");
  el("key").append(row);
  for (const i of triple(g * 3)) {
    const b = document.createElement("button");
    b.textContent = glyph(i);
    b.title = "Slot " + (i + 1) + " · " + (KEY[i] === " " ? "space" : KEY[i]);
    b.setAttribute("aria-label", b.title);
    b.onclick = () => {
      j = i;
      scope = 0;
      muted = false;
      render();
    };
    row.append(b);
  }
}
for (const id of ["first", "second"]) {
  for (const n of digits) el(id).add(new Option(n, n));
  el(id).onchange = () => {
    const other = el(id === "first" ? "second" : "first");
    if (other.value === el(id).value) other.selectedIndex = (other.selectedIndex + 1) % 10;
    render();
  };
}
function describe(a, b) {
  if (scope === 2)
    return "All nine blocks of six letters combine to give the full comparison. Each color marks a contribution to one side. The winner below uses all ten costs.";
  const offset = Math.floor(j / 3) * 3,
    u = Math.floor(j / 18),
    v = Math.floor(j / 6) % 3;
  const phase =
    u === 0 && v === 0
      ? "The location of a stroke is absent here."
      : "The weights vary " +
        (u && v ? "in diagonal bands" : u ? "across columns" : "across rows") +
        ".";
  if (scope === 0 && (j === 1 || j === 2)) {
    const dir = gap(W[j], a, b);
    const verdict =
      dir === 0
        ? "This letter gives both digits the same cost per unit."
        : "Every unit favors " + (dir > 0 ? a : b) + " over " + (dir > 0 ? b : a) + ".";
    return (
      "Slots 2 and 3 measure the same thing. Both sum squared changes in brightness along the down-right diagonal. " +
      verdict
    );
  }
  if (offset === 0)
    return "The first reading is −2 times the second. The third repeats the second. These three slots share one measurement of diagonal edge strength.";
  if (offset === 3)
    return "This group compares how much the ink changes horizontally and vertically. Its last two measurements are identical.";
  if (offset === 21)
    return "The two f’s use the same weights. Their readings sum to the negative of slot 22. So the whole triple uses just one reading times the difference between two weight vectors.";
  if (offset === 51)
    return "The three readings sum to zero. Knowing two fixes the third. The last weight still matters. Subtracting it from both other weights gives the two effective coefficients.";
  if (offset === 36 && scope === 1)
    return "These three slots use column patterns. Their weights set the strength and sign of each pattern for the chosen pair of digits.";
  const end =
    offset % 6 === 3
      ? "The three readings sum to zero."
      : "This triple can also carry a shared term, so its sum can be nonzero.";
  return phase + " " + end;
}
function render() {
  const z = examples[el("image").selectedIndex],
    a = +el("first").value,
    b = +el("second").value;
  const group = triple(j),
    ids = scope === 0 ? [j] : scope === 1 ? group : slots;
  buttons("key").forEach((btn, i) => {
    btn.setAttribute("aria-pressed", ids.includes(i));
    btn.parentElement.classList.toggle("active", scope === 2 || group.includes(i));
  });
  press("scope", scope);
  const jump = [1, 36, 21, 51].findIndex((p, i) =>
    i ? scope === 1 && p === group[0] : scope === 0 && p === j,
  );
  press("jump", jump);
  const chosen = weighted(z.f, ids),
    all = gap(z.scores, a, b),
    contrib = gap(chosen, a, b);
  const rest = all - contrib,
    active = muted ? rest : all;
  const s = z.scores.map((v, k) => (muted ? v - chosen[k] : v));
  const map = pixels.map((p) => sum(ids.map((i) => gap(W[i], a, b) * z.maps[i][p])));
  draw("ink", z.I);
  draw("heat", z.I, map, "vote", scaleMax(map));
  txt(
    "probeTitle",
    scope === 2 ? "Entire key" : scope === 0 && KEY[j] === " " ? "Space" : "“" + label(ids) + "”",
  );
  txt(
    "probeRange",
    scope === 0 ? "SLOT " + (j + 1) : "SLOTS " + (ids[0] + 1) + "–" + (ids[ids.length - 1] + 1),
  );
  el("maplabels").innerHTML = '<b class="b">Toward ' + b + '</b><b class="a">Toward ' + a + "</b>";
  txt("story", describe(a, b));
  txt(
    "mathline",
    scope === 0
      ? "Reading " + signed(z.f[j], 3) + " × weight gap " + signed(gap(W[j], a, b), 4)
      : "Sum of " + ids.length + " weighted readings",
  );
  const line = (name, x) => "<div><span>" + name + "</span><b>" + val(x) + "</b></div>";
  el("ledger").innerHTML =
    line(
      "Selected " + (ids.length === 1 ? "slot" : "slots") + (muted ? " (before muting)" : ""),
      contrib,
    ) +
    (scope === 2 ? "" : line("Other " + (54 - ids.length) + " slots", rest)) +
    line("Current lead of " + a + " over " + b, active);
  txt(
    "mute",
    (muted ? "Restore " : "Mute ") +
      (scope === 0 ? "slot " + (j + 1) : scope === 1 ? "triple" : "all slots"),
  );
  el("mute").setAttribute("aria-pressed", muted);
  const win = winner(s),
    tie = s.filter((x) => x === s[win]).length > 1;
  txt("readout", tie ? "Tie → " + win : "Model reads " + win);
  txt(
    "state",
    muted
      ? scope === 2
        ? "All costs tied. First digit wins."
        : ids.length + " muted"
      : "Original weights",
  );
  el("scores").innerHTML = s
    .map(
      (cost, i) =>
        '<div class="' + (i === win ? "won" : "") + '"><b>' + i + "</b>" + signed(cost) + "</div>",
    )
    .join("");
  const t = el("traces");
  t.replaceChildren();
  if (scope !== 2) {
    const table = document.createElement("table");
    const header = table.createTHead().insertRow();
    for (const name of ["Slot", "Reading", "Wt. " + b, "Wt. " + a, "For " + a]) {
      const th = document.createElement("th");
      th.textContent = name;
      header.append(th);
    }
    const body = table.createTBody();
    for (const i of group) {
      const row = body.insertRow();
      if (ids.includes(i)) row.className = "em";
      const values = [
        i + 1 + " " + glyph(i),
        signed(z.f[i], 3),
        signed(W[i][b], 4),
        signed(W[i][a], 4),
        signed(z.f[i] * gap(W[i], a, b)),
      ];
      for (const v of values) row.insertCell().textContent = v;
      row.lastChild.className = color(z.f[i] * gap(W[i], a, b));
    }
    t.append(table);
    const text = document.createElement("p");
    text.className = "small muted aside";
    text.textContent =
      "Original triple. Each reading × (weight for " +
      b +
      " − weight for " +
      a +
      ") gives the vote for " +
      a +
      ". The readings sum to " +
      signed(sum(group.map((i) => z.f[i])), 4) +
      ".";
    t.append(text);
  }
  txt(
    "power",
    (scope === 0 ? "Slot " : "One member of this selection, slot ") +
      (j + 1) +
      " uses " +
      (KEY[j] === " " ? "a space" : "“" + KEY[j] + "”") +
      ", ASCII " +
      KEY.charCodeAt(j) +
      ". Its weights for digits 0 through 9 are",
  );
  el("coeffs").className = "math aside";
  paintBars(ids, a, b);
  txt("coeffs", W[j].map((v, i) => i + " → " + signed(v, 5)).join("   ·   "));
}
el("image").onchange = render;
el("mute").onclick = () => {
  muted = !muted;
  render();
};
wire("scope", 0, (k) => {
  scope = k;
  muted = false;
  render();
});
function preset(k) {
  j = [1, 36, 21, 51][k];
  scope = k === 0 ? 0 : 1;
  muted = false;
  el("image").selectedIndex = k === 0 ? 0 : 1;
  el("first").value = "7";
  el("second").value = "3";
  render();
}

// Predefined triples make a simple control for why &zw is the worked example.
function groupTable() {
  const t = document.createElement("table"),
    head = t.createTHead().insertRow();
  for (const name of ["Group", "Change for 7", "Only this", "All except"]) {
    const th = document.createElement("th");
    th.textContent = name;
    head.append(th);
  }
  const body = t.createTBody();
  for (let g = 0; g < 18; g++) {
    const ids = triple(3 * g),
      row = body.insertRow();
    const delta = weighted(
      moved.f.map((v, i) => v - original.f[i]),
      ids,
    );
    const only = winner(original.scores.map((v, i) => v + delta[i]));
    const other = winner(moved.scores.map((v, i) => v - delta[i]));
    if (only === 7) row.className = "em";
    for (const v of [label(ids), signed(gap(delta)), only, other]) row.insertCell().textContent = v;
    row.cells[1].className = color(gap(delta));
  }
  el("groups").append(t);
}
let target = 10 * 22 + 10,
  landscape,
  maxProbe;
function drawBars() {
  const row = Math.floor(target / 22),
    col = target % 22;
  txt("at", "Row " + (row + 3) + ", column " + (col + 3) + " (from 0)");
  for (const [i, map] of landscape.entries()) {
    const canvas = el("stroke" + i),
      ctx = canvas.getContext("2d"),
      size = 20;
    canvas.width = canvas.height = size * 22;
    map.forEach((v, q) => {
      const rgb = blend(white, v > 0 ? green : red, Math.abs(v) / maxProbe);
      ctx.fillStyle = "rgb(" + rgb.join(",") + ")";
      ctx.fillRect((q % 22) * size, Math.floor(q / 22) * size, size, size);
    });
    const x = size * (col + 0.5),
      y = size * (row + 0.5);
    // Keep the three-pixel direction visible even at the edge of the scan.
    const [dy, dx] = directions[i];
    for (const k of [-1, 0, 1]) {
      const px = x + k * size * dx, py = y + k * size * dy;
      ctx.fillStyle = "white";
      ctx.fillRect(px - 10, py - 10, 20, 20);
      ctx.fillStyle = "#172e35";
      ctx.fillRect(px - 7, py - 7, 14, 14);
    }
    el("barVal" + i).innerHTML = val(map[target]);
  }
}
function paintBars(ids, a, b) {
  landscape = probes.map((arr) => arr.map((f) => sum(ids.map((i) => gap(W[i], a, b) * f[i]))));
  maxProbe = Math.max(...landscape.map(scaleMax));
  const name =
    ids.length === 54
      ? "all 54 slots"
      : ids.length === 1
        ? "slot " + (j + 1)
        : "the triple " + label(ids);
  txt("probeName", name);
  press("quick", scope === 2 ? 3 : scope === 1 ? [-1, 36, 51].indexOf(ids[0]) : j === 1 ? 0 : -1);
  el("strokeLegend").innerHTML = '<b class="b">Toward ' + b + '</b><b class="a">Toward ' + a + "</b>";
  let story =
    "A change of color across a square means that moving the very same stroke changes how much it counts.";
  if (maxProbe < 1e-9) story = "These test strokes have zero net weight for this comparison.";
  else if (ids.every((i) => i < 6))
    story =
      "The color is uniform inside each square. The direction of a stroke can matter here, but its location cannot.";
  if (ids.length === 1 && j === 1 && maxProbe > 1e-9)
    story +=
      " The rising diagonal counts five times as much as the falling one for these three-pixel strokes.";
  if (ids.length === 3 && ids[0] === 36 && a === 7 && b === 3)
    story =
      "Each column has one color. Try the same vertical stroke in the middle, then near the right edge. Its vote switches sides.";
  txt("barstory", story);
  drawBars();
}
["Horizontal", "Vertical", "Rising /", "Falling \\"].forEach((title, i) => {
  const fig = document.createElement("figure");
  fig.innerHTML =
    "<figcaption>" +
    title +
    ' <b id="barVal' +
    i +
    '"></b></figcaption><canvas id="stroke' +
    i +
    '" tabindex="0" aria-label="' +
    title +
    ' stroke. Use arrow keys to move."></canvas>';
  el("bars").append(fig);
  const canvas = el("stroke" + i),
    limit = (x) => Math.min(21, Math.max(0, x));
  function pick(e) {
    const r = canvas.getBoundingClientRect();
    target =
      22 * limit(Math.floor(((e.clientY - r.top) * 22) / r.height)) +
      limit(Math.floor(((e.clientX - r.left) * 22) / r.width));
    drawBars();
  }
  canvas.onclick = pick;
  canvas.onpointermove = (e) => {
    if (e.pointerType === "mouse") pick(e);
  };
  canvas.onkeydown = (e) => {
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (step) {
      e.preventDefault();
      target = 22 * limit(Math.floor(target / 22) + step[1]) + limit((target % 22) + step[0]);
      drawBars();
    }
  };
});
groupTable();
wire("quick", 0, (k) => {
  if (k < 3) j = [1, 36, 51][k];
  scope = [0, 1, 1, 2][k];
  muted = false;
  render();
});
wire("jump", 0, preset);
preset(0);
