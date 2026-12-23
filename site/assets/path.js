/* The drawing on the start page: a neural differential equation of the package's shape learns a path through made-up cells.
   Every cell has two places: z from the encoder (given here) and a point on the path, solved from the earliest cell to the cell's time.
   The three pictures are three views of one curve: both latent numbers, and each of them against time. */
(() => {
  const root = document.querySelector('#views'); if (!root) return;
  const $ = (s) => root.querySelector(s), calm = matchMedia('(prefers-reduced-motion: reduce)');
  const random = (seed) => () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const normal = (r) => () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

  // ---- made-up cells: a time between 0 and 1, and a place near a bending line
  const N = 120, SPREAD = .24, WIDE = 6.3, HIGH = 3.45, MID = -.05, t = new Float64Array(N), z = new Float64Array(2 * N);
  {
    const via = [[-2.45, -1.05], [-2.2, .45], [-1.05, 1.2], [.05, .45], [.35, -.75], [1.35, -1.3], [2.4, -.6], [2.15, .7]], m = via.length - 1, r = random(3), g = normal(r);
    const P = (j) => via[j] ?? [0, 1].map((c) => j < 0 ? 2 * via[0][c] - via[1][c] : 2 * via[m][c] - via[m - 1][c]);
    t.set(Array.from({ length: N }, r).sort((a, b) => a - b)); const lo = t[0], hi = t[N - 1];
    for (let i = 0; i < N; i++) { t[i] = (t[i] - lo) / (hi - lo); const f = Math.min(m - 1e-9, t[i] * m), j = Math.floor(f), u = f - j, [a, b, c, d] = [P(j - 1), P(j), P(j + 1), P(j + 2)]; for (const k of [0, 1]) z[2 * i + k] = .5 * (2 * b[k] + (c[k] - a[k]) * u + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * u * u + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * u ** 3) + g() * SPREAD * (i ? 1 : .3); }
  }

  // ---- the equation dz/dt = W2 elu(W1 z + b1) + b2 with 25 hidden units, and the gradient of the loss with respect to its 127 weights
  const H = 25, B1 = 2 * H, W2 = 3 * H, B2 = 5 * H, SIZE = 5 * H + 2, STEPS = 600; let w, grad, m1, m2, step = 0, q;
  const field = (x, y, o, h, at) => { let u = w[B2], v = w[B2 + 1]; for (let i = 0; i < H; i++) { const a = w[2 * i] * x + w[2 * i + 1] * y + w[B1 + i], e = a > 0 ? a : Math.exp(a) - 1; if (h) { h[at + i] = e; h[at + H + i] = a > 0 ? 1 : e + 1; } u += w[W2 + i] * e; v += w[W2 + H + i] * e; } o[0] = u; o[1] = v; };
  const pull = (x, y, h, at, gu, gv, o) => { let gx = 0, gy = 0; for (let i = 0; i < H; i++) { const e = h[at + i], g = (w[W2 + i] * gu + w[W2 + H + i] * gv) * h[at + H + i]; grad[W2 + i] += gu * e; grad[W2 + H + i] += gv * e; grad[2 * i] += g * x; grad[2 * i + 1] += g * y; grad[B1 + i] += g; gx += g * w[2 * i]; gy += g * w[2 * i + 1]; } grad[B2] += gu; grad[B2 + 1] += gv; o[0] = gx; o[1] = gy; };
  const K = [0, 1, 2, 3].map(() => [0, 0]), D = [0, 1, 2, 3].map(() => [0, 0]), IN = new Float64Array(8 * N), HID = new Float64Array(8 * H * N);
  // one step of the Runge-Kutta 3/8 rule, the one torchdiffeq calls rk4
  const move = (x, y, h, o, i) => {
    const f = (j, a, b) => { if (i === undefined) return field(a, b, K[j]); IN[8 * i + 2 * j] = a; IN[8 * i + 2 * j + 1] = b; field(a, b, K[j], HID, (4 * i + j) * 2 * H); }, [a, b, c, d] = K;
    f(0, x, y); f(1, x + h * a[0] / 3, y + h * a[1] / 3); f(2, x + h * (b[0] - a[0] / 3), y + h * (b[1] - a[1] / 3)); f(3, x + h * (a[0] - b[0] + c[0]), y + h * (a[1] - b[1] + c[1]));
    o[0] = x + h * (a[0] + 3 * (b[0] + c[0]) + d[0]) / 8; o[1] = y + h * (a[1] + 3 * (b[1] + c[1]) + d[1]) / 8;
  };
  const solve = (keep) => { const p = new Float64Array(2 * N), o = [z[0], z[1]]; p.set(o); for (let i = 1; i < N; i++) { move(o[0], o[1], t[i] - t[i - 1], o, keep ? i : undefined); p[2 * i] = o[0]; p[2 * i + 1] = o[1]; } return p; };
  const learn = () => { // loss: squared distance between the two places of a cell, averaged over the cells
    const p = solve(true); let ax = 0, ay = 0; grad.fill(0);
    for (let i = N - 1; i; i--) {
      const h = t[i] - t[i - 1], g = (j, a, b) => pull(IN[8 * i + 2 * j], IN[8 * i + 2 * j + 1], HID, (4 * i + j) * 2 * H, a, b, D[j]), [a, b, c, d] = D; ax += 2 * (p[2 * i] - z[2 * i]) / N; ay += 2 * (p[2 * i + 1] - z[2 * i + 1]) / N;
      g(3, ax * h / 8, ay * h / 8); g(2, 3 * ax * h / 8 + h * d[0], 3 * ay * h / 8 + h * d[1]); g(1, 3 * ax * h / 8 + h * (c[0] - d[0]), 3 * ay * h / 8 + h * (c[1] - d[1])); g(0, ax * h / 8 + h * (d[0] + (b[0] - c[0]) / 3), ay * h / 8 + h * (d[1] + (b[1] - c[1]) / 3));
      ax += a[0] + b[0] + c[0] + d[0]; ay += a[1] + b[1] + c[1] + d[1];
    }
    step++; const rate = .02 * Math.min(1, 1.6 - 1.5 * step / STEPS);
    for (let i = 0; i < SIZE; i++) { m1[i] = .9 * m1[i] + .1 * grad[i]; m2[i] = .999 * m2[i] + .001 * grad[i] ** 2; w[i] -= rate * m1[i] / (1 - .9 ** step) / (Math.sqrt(m2[i] / (1 - .999 ** step)) + 1e-8); }
  };
  const forget = (seed) => { const g = normal(random(seed)); [w, grad, m1, m2] = [0, 0, 0, 0].map(() => new Float64Array(SIZE)); for (let i = 0; i < SIZE; i++) w[i] = g() * (i < W2 ? 1 : i < B2 ? .05 : 0); step = 0; q = solve(); };

  // ---- drawing
  const views = Object.fromEntries(['plane', 'side', 'foot'].map((n) => [n, { c: $(`.${n} canvas`), n }])); let paint, seeds = [], share = .5, picked = 36, playing = false, since, k = 1, beside;
  const hex = (v) => [1, 3, 5].map((i) => parseInt(v.slice(i, i + 2), 16)), mix = (a, b, s) => a.map((v, i) => Math.round(v + (b[i] - v) * s));
  const colours = () => { const s = getComputedStyle(root), v = (n) => s.getPropertyValue(n).trim(), [a, b, c] = ['--data', '--method', '--code'].map((n) => hex(v(n))); paint = { time: Array.from({ length: 65 }, (_, i) => `rgb(${i < 32 ? mix(a, b, i / 32) : mix(b, c, (i - 32) / 32)})`), ink: v('--ink'), paper: v('--paper'), panel: v('--panel'), plate: v('--plate'), strong: v('--strong'), soft: v('--soft') }; };
  const hue = (s) => paint.time[Math.round(Math.max(0, Math.min(1, s)) * 64)];
  const at = (i, c) => z[2 * i + c] + (q[2 * i + c] - z[2 * i + c]) * share;
  const size = () => {
    for (const v of Object.values(views)) { const r = v.c.getBoundingClientRect(), d = Math.min(2, devicePixelRatio || 1); v.W = r.width; v.H = r.height; v.c.width = Math.round(v.W * d); v.c.height = Math.round(v.H * d); v.x = v.c.getContext('2d'); v.x.setTransform(d, 0, 0, d, 0, 0); v.x.lineCap = v.x.lineJoin = 'round'; }
    const { plane: p, side: s, foot: f } = views; k = p.W / WIDE; beside = Math.abs(p.c.getBoundingClientRect().top - s.c.getBoundingClientRect().top) < 2; const gap = p.W < 500 ? 17 : 23, r = random(8); seeds = [];
    p.X = (x) => p.W / 2 + x * k; p.Y = (y) => p.H / 2 - (y - MID) * k; f.X = p.X; f.Y = (s) => 20 + s * (f.H - 38); const ks = s.H / HIGH; s.X = (u) => 26 + u * (s.W - 48); s.Y = (y) => s.H / 2 - (y - MID) * ks;
    for (let j = 0, y = gap / 2; y < p.H; y += gap * .87, j++) for (let x = j % 2 ? gap : gap / 2; x < p.W; x += gap) { const a = (x + (r() - .5) * gap * .7 - p.W / 2) / k, b = (p.H / 2 - y - (r() - .5) * gap * .7) / k + MID; let d = 0; for (let i = 0; i < N; i++) d += Math.exp(-((z[2 * i] - a) ** 2 + (z[2 * i + 1] - b) ** 2) / .5); seeds.push([a, b, Math.min(3, Math.floor(d / 2.2))]); }
    draw();
  };
  // short strokes along the current: thin where they start, thick where they lead, faint where there are no cells to learn from
  const PARTS = 6, FAINT = [.16, .34, .55, .8];
  const current = ({ x: c, X, Y }) => {
    const o = [0, 0], lines = FAINT.map(() => Array.from({ length: PARTS }, () => [])), far = .4;
    for (const [a, b, d] of seeds) { let x = a, y = b; field(x, y, o); const h = Math.min(.036, far / (Math.hypot(o[0], o[1]) + 1e-9)) / PARTS; for (let s = 0; s < PARTS; s++) { const u = x, v = y; field(x, y, o); field(x + o[0] * h / 2, y + o[1] * h / 2, o); x += o[0] * h; y += o[1] * h; lines[d][s].push(X(u), Y(v), X(x), Y(y)); } }
    c.strokeStyle = paint.strong; lines.forEach((parts, d) => { c.globalAlpha = FAINT[d]; parts.forEach((l, s) => { c.lineWidth = .7 + 1.5 * s / (PARTS - 1); c.beginPath(); for (let i = 0; i < l.length; i += 4) { c.moveTo(l[i], l[i + 1]); c.lineTo(l[i + 2], l[i + 3]); } c.stroke(); }); }); c.globalAlpha = 1;
  };
  const LINE = 220;
  const draw = () => {
    if (!q || !views.plane.W) return; if (!paint) colours();
    const { plane, side, foot } = views, small = plane.W < 500, dot = small ? 3 : 4.2, o = [z[0], z[1]], line = [[0, ...o]]; for (let i = 1; i <= LINE; i++) { move(o[0], o[1], 1 / LINE, o); line.push([i / LINE, o[0], o[1]]); }
    const spots = { plane: (s, x, y) => [plane.X(x), plane.Y(y)], side: (s, x, y) => [side.X(s), side.Y(y)], foot: (s, x, y) => [foot.X(x), foot.Y(s)] };
    for (const v of Object.values(views)) {
      const c = v.x, to = spots[v.n]; c.clearRect(0, 0, v.W, v.H); if (v === plane) current(v);
      c.lineWidth = 1.1; for (let i = 0; i < N; i++) { const [a, b] = to(t[i], z[2 * i], z[2 * i + 1]), [d, e] = to(t[i], q[2 * i], q[2 * i + 1]); c.strokeStyle = hue(t[i]); c.globalAlpha = .6; c.beginPath(); c.moveTo(a, b); c.lineTo(d, e); c.stroke(); c.globalAlpha = 1; c.beginPath(); c.arc(a, b, dot * .55, 0, 7); c.fillStyle = v === plane ? paint.plate : paint.paper; c.fill(); c.stroke(); }
      c.strokeStyle = v === plane ? paint.plate : paint.paper; c.lineWidth = small ? 7 : 9; c.beginPath(); line.forEach((p, i) => { const s = to(...p); i ? c.lineTo(...s) : c.moveTo(...s); }); c.stroke();
      c.lineWidth = small ? 3.6 : 4.6; for (let i = 0; i < LINE; i += 4) { c.strokeStyle = hue(i / LINE); c.beginPath(); for (let j = i; j <= i + 4; j++) { const s = to(...line[j]); j > i ? c.lineTo(...s) : c.moveTo(...s); } c.stroke(); }
      c.lineWidth = 1.2; c.strokeStyle = v === plane ? paint.plate : paint.paper; for (let i = 0; i < N; i++) { c.beginPath(); c.arc(...to(t[i], at(i, 0), at(i, 1)), dot, 0, 7); c.fillStyle = hue(t[i]); c.fill(); c.stroke(); }
      marks(v, small); chosen(v, to, dot);
    }
    say();
  };
  const word = (c, text, x, y, align = 'center', bold) => { c.font = `${bold ? 700 : 400} 15px Atkinson, sans-serif`; c.textAlign = align; c.textBaseline = 'middle'; c.lineWidth = 5; c.strokeStyle = paint.plate; c.strokeText(text, x, y); c.fillStyle = paint.ink; c.fillText(text, x, y); };
  const marks = (v, small) => { // where time begins and ends, and where the path starts
    const c = v.x; c.font = '400 14px Atkinson, sans-serif'; c.fillStyle = paint.soft; c.textBaseline = 'middle'; c.textAlign = 'left';
    if (v.n === 'side') { c.fillText('time 0', 10, v.H - 11); c.textAlign = 'right'; c.fillText('1', v.W - 14, v.H - 11); } else if (v.n === 'foot') { c.textAlign = 'right'; c.fillText('time 0', v.W - 10, 14); c.fillText('1', v.W - 10, v.H - 13); }
    else { const x = v.X(z[0]), y = v.Y(z[1]); c.strokeStyle = paint.ink; c.lineWidth = 2; c.beginPath(); c.arc(x, y, small ? 7 : 10, 0, 7); c.stroke(); word(c, 'earliest cell', Math.max(46, x), y + (small ? 19 : 25)); }
  };
  const chosen = (v, to, dot) => { // the picked cell, its two places, and the lines that lead to the other views
    const c = v.x, i = picked, e = to(t[i], z[2 * i], z[2 * i + 1]), p = to(t[i], q[2 * i], q[2 * i + 1]), m = to(t[i], at(i, 0), at(i, 1)); c.strokeStyle = paint.ink; c.lineWidth = 1.2; c.setLineDash([2, 5]); c.beginPath();
    if (v.n === 'plane') { if (beside) { c.moveTo(v.W, m[1]); c.lineTo(...m); } c.moveTo(m[0], v.H); c.lineTo(...m); } else if (v.n === 'foot') { c.moveTo(m[0], 0); c.lineTo(...m); } else if (beside) { c.moveTo(0, m[1]); c.lineTo(...m); } c.stroke(); c.setLineDash([]);
    c.lineWidth = 2; c.beginPath(); c.moveTo(...e); c.lineTo(...p); c.stroke();
    const ring = (s, r, fill, edge) => { c.beginPath(); c.arc(...s, r, 0, 7); c.fillStyle = fill; c.fill(); if (edge) { c.strokeStyle = edge; c.lineWidth = 2; c.stroke(); } }; ring(e, dot * .9, paint.paper, paint.ink); ring(p, dot * .9, paint.ink); ring(m, dot + 3, paint.ink); ring(m, dot + 1, paint.paper); ring(m, dot, hue(t[i]));
    if (v.n !== 'plane') return; const dx = e[0] - p[0], dy = e[1] - p[1], l = Math.hypot(dx, dy) || 1, put = (text, [x, y], s) => { const a = s * dx / l, b = s * dy / l, side = Math.abs(a) > .5 ? a > 0 ? 'left' : 'right' : 'center'; word(c, text, x + a * 14, y + b * (side === 'center' ? 19 : 14), side); }; if (!playing) { put('encoder', e, 1); put('path', p, -1); }
  };
  const say = () => {
    const i = picked, far = Math.hypot(z[2 * i] - q[2 * i], z[2 * i + 1] - q[2 * i + 1]); let sum = 0; for (let j = 0; j < N; j++) sum += Math.hypot(z[2 * j] - q[2 * j], z[2 * j + 1] - q[2 * j + 1]);
    $('.says').textContent = playing ? `The path learns, step ${step}. Mean distance to the cells: ${(sum / N).toFixed(2)}` : `Cell at time ${t[i].toFixed(2)}: its two places are ${far.toFixed(2)} apart.`;
  };

  // ---- learning, and the controls
  const tick = (now) => { // slow at first, when most happens: about five seconds, whatever the screen's rate
    if (!playing) return; since ??= now; const goal = Math.min(STEPS, STEPS * ((now - since) / 4800) ** 2); for (let n = 16; n-- && step < goal;) learn(); q = solve(); if (step >= STEPS) playing = false; draw(); if (playing) requestAnimationFrame(tick);
  };
  const begin = (seed) => { forget(seed); if (calm.matches) { while (step < STEPS) learn(); q = solve(); draw(); } else { since = undefined; if (!playing) { playing = true; requestAnimationFrame(tick); } } };
  const pick = (i) => { picked = i; if (!playing) draw(); };
  const near = (v, e) => { const r = v.c.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; let best = 40, who = -1; for (let i = 0; i < N; i++) { const a = v.n === 'side' ? v.X(t[i]) : v.X(at(i, 0)), b = v.n === 'foot' ? v.Y(t[i]) : v.Y(at(i, 1)), d = Math.hypot(a - x, b - y); if (d < best) { best = d; who = i; } } if (who >= 0 && who !== picked) pick(who); };
  for (const v of Object.values(views)) { v.c.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse') near(v, e); }); v.c.addEventListener('pointerdown', (e) => near(v, e)); }
  const slide = $('input'); const mixed = () => { share = +slide.value; const a = (1 - share).toFixed(2).replace(/0$/, ''), b = share.toFixed(2).replace(/0$/, ''); $('.vae').textContent = a; $('.ode').textContent = b; slide.setAttribute('aria-valuetext', `${Math.round(100 - share * 100)} % encoder, ${Math.round(share * 100)} % path`); draw(); }; slide.oninput = mixed;
  let seed = 1; $('.again').onclick = () => begin(++seed); const tour = [36, 101, 20, 56, 68]; $('.other').onclick = () => pick(tour[(tour.indexOf(picked) + 1) % tour.length]);
  const again = () => { colours(); draw(); }; addEventListener('zf-theme', again); matchMedia('(prefers-color-scheme: dark)').addEventListener('change', again);
  forget(seed); new ResizeObserver(size).observe(root); document.fonts?.ready.then(draw); mixed();
  new IntersectionObserver((seen, o) => { if (seen.some((s) => s.isIntersecting)) { o.disconnect(); begin(seed); } }, { rootMargin: '-80px' }).observe(views.plane.c);
})();
