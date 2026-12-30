// Finds the garment in a photo, on the phone itself. Model: U2-Net-p (Apache 2.0), run with onnxruntime-web (MIT).
import * as ort from './vendor/ort.mjs';
let ready;
// The page sends the two big files: it may fetch every file of the app, a worker may not.
async function load({ wasm, model }) {
  ort.env.wasm.numThreads = 1; ort.env.wasm.wasmBinary = wasm;
  return ort.InferenceSession.create(model, { executionProviders: ['wasm'] });
}

const S = 320;
function box(src, w, h, r) { // mean over a (2r+1) square
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) { let sum = 0, n = 0; const o = y * w;
    for (let x = 0; x < r && x < w; x++) { sum += src[o + x]; n++; }
    for (let x = 0; x < w; x++) { if (x + r < w) { sum += src[o + x + r]; n++; } if (x - r - 1 >= 0) { sum -= src[o + x - r - 1]; n--; } tmp[o + x] = sum / n; } }
  for (let x = 0; x < w; x++) { let sum = 0, n = 0;
    for (let y = 0; y < r && y < h; y++) { sum += tmp[y * w + x]; n++; }
    for (let y = 0; y < h; y++) { if (y + r < h) { sum += tmp[(y + r) * w + x]; n++; } if (y - r - 1 >= 0) { sum -= tmp[(y - r - 1) * w + x]; n--; } out[y * w + x] = sum / n; } }
  return out;
}
function dropSpecks(m) { // keep the biggest shape and anything at least 6% of it (a pair of shoes is two shapes)
  const id = new Int32Array(S * S), size = [0], stack = [];
  for (let i = 0; i < S * S; i++) { if (id[i] || m[i] < .35) continue;
    const k = size.length; size.push(0); stack.push(i); id[i] = k;
    while (stack.length) { const p = stack.pop(), x = p % S; size[k]++;
      for (const q of [x ? p - 1 : -1, x < S - 1 ? p + 1 : -1, p - S, p + S]) if (q >= 0 && q < S * S && !id[q] && m[q] >= .35) { id[q] = k; stack.push(q); } } }
  const big = Math.max(...size);
  for (let i = 0; i < S * S; i++) if (id[i] && size[id[i]] < big * .06) m[i] = 0;
  return big / (S * S);
}

onmessage = async ({ data: { job, small, full, files } }) => {
  try {
    const session = await (ready ||= load(files).catch(e => { ready = null; throw e; }));
    const d = small.data, x = new Float32Array(3 * S * S); let max = 1;
    for (let i = 0; i < d.length; i++) if (i % 4 < 3 && d[i] > max) max = d[i];
    for (let i = 0; i < S * S; i++) for (let c = 0; c < 3; c++) x[c * S * S + i] = (d[i * 4 + c] / max - [.485, .456, .406][c]) / [.229, .224, .225][c];
    const out = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, S, S]) });
    const m = Float32Array.from(out[session.outputNames[0]].data);
    let lo = Infinity, hi = -Infinity; for (const v of m) { if (v < lo) lo = v; if (v > hi) hi = v; }
    for (let i = 0; i < m.length; i++) m[i] = (m[i] - lo) / (hi - lo + 1e-6);
    const area = hi < .3 ? 0 : dropSpecks(m);

    // Scale the mask up, then let the photo's own edges sharpen it (a guided filter).
    const { width: w, height: h, data: px } = full, p = new Float32Array(w * h), g = new Float32Array(w * h);
    for (let y = 0; y < h; y++) { const fy = Math.min(S - 1.001, Math.max(0, (y + .5) * S / h - .5)), y0 = fy | 0, ty = fy - y0;
      for (let xx = 0; xx < w; xx++) { const fx = Math.min(S - 1.001, Math.max(0, (xx + .5) * S / w - .5)), x0 = fx | 0, tx = fx - x0, a = y0 * S + x0, i = y * w + xx;
        p[i] = (m[a] * (1 - tx) + m[a + 1] * tx) * (1 - ty) + (m[a + S] * (1 - tx) + m[a + S + 1] * tx) * ty;
        g[i] = (px[i * 4] * .299 + px[i * 4 + 1] * .587 + px[i * 4 + 2] * .114) / 255; } }
    const r = Math.max(3, Math.round(Math.max(w, h) / 160)), mul = (a, b) => a.map((v, i) => v * b[i]);
    const mg = box(g, w, h, r), mp = box(p, w, h, r), gp = box(mul(g, p), w, h, r), gg = box(mul(g, g), w, h, r);
    const A = new Float32Array(w * h), B = new Float32Array(w * h);
    for (let i = 0; i < A.length; i++) { A[i] = (gp[i] - mg[i] * mp[i]) / (gg[i] - mg[i] * mg[i] + 4e-4); B[i] = mp[i] - A[i] * mg[i]; }
    const mA = box(A, w, h, r), mB = box(B, w, h, r), alpha = new Uint8ClampedArray(w * h);
    for (let i = 0; i < alpha.length; i++) { let v = (mA[i] * g[i] + mB[i] - .32) / .36; v = v < 0 ? 0 : v > 1 ? 1 : v; alpha[i] = 255 * v * v * (3 - 2 * v); }
    postMessage({ job, alpha, area }, [alpha.buffer]);
  } catch (e) { postMessage({ job, error: String(e?.message || e) }); }
};
