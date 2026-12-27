/* WESAL — feature builder, ported line for line from the trainer's
 * ecu_pipeline.py (fill_missing + chunk_features) so a live window produces
 * the same 3000 numbers the forest was trained on.
 *
 * seq: array of frames, each a length-300 row:
 *   [pose 33 x (x,y,z,visibility), hand A 21 x (x,y,z,1|0), hand B 21 x (x,y,z,1|0)]
 *
 * Rules taken from the trainer:
 *   - a frame is "missing" only when every value in it is zero
 *   - missing frames are linearly interpolated per coordinate from the
 *     detected frames; leading/trailing missing frames are dropped
 *   - 10 equal chunks by frame count, rounded half to even, then averaged
 *   - chunk-major output, float32, no normalisation
 */

export const CHUNKS = 10;
export const POINTS = 75;
export const PER_FRAME = POINTS * 4;
export const FEATURES = CHUNKS * PER_FRAME;

/* Python's round(): halves go to the even neighbour */
function roundHalfEven(v) {
  const f = Math.floor(v);
  const d = v - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

export function fillMissing(seq, eps = 1e-6) {
  const F = seq.length;
  const present = new Array(F);
  let any = false;
  for (let i = 0; i < F; i++) {
    let s = 0;
    const row = seq[i];
    for (let k = 0; k < PER_FRAME; k++) s += Math.abs(row[k]);
    present[i] = s > eps;
    if (present[i]) any = true;
  }
  if (!any) return null;

  const idxPresent = [];
  for (let i = 0; i < F; i++) if (present[i]) idxPresent.push(i);

  const out = seq.map((r) => Float32Array.from(r));
  for (let j = 0; j < PER_FRAME; j++) {
    for (let i = 0; i < F; i++) {
      if (present[i]) continue;
      // np.interp: linear between the neighbouring detected frames
      let a = idxPresent[0], b = idxPresent[idxPresent.length - 1];
      for (const v of idxPresent) { if (v <= i) a = v; }
      for (const v of idxPresent) { if (v >= i) { b = v; break; } }
      const t = a === b ? 0 : (i - a) / (b - a);
      out[i][j] = out[a][j] * (1 - t) + out[b][j] * t;
    }
  }

  // drop leading / trailing missing frames
  let first = present.indexOf(true);
  let last = present.lastIndexOf(true);
  return out.slice(first, last + 1);
}

export function chunkFeatures(seq) {
  const F = seq.length;
  const out = new Float32Array(FEATURES);
  for (let k = 0; k < CHUNKS; k++) {
    let a = roundHalfEven((k * F) / CHUNKS);
    let b = roundHalfEven(((k + 1) * F) / CHUNKS);
    if (b <= a) b = Math.min(a + 1, F);
    if (a >= F) { a = F - 1; b = F; }   // windows shorter than 10 frames
    const m = b - a;
    const base = k * PER_FRAME;
    for (let p = 0; p < PER_FRAME; p++) {
      let s = 0;
      for (let i = a; i < b; i++) s += seq[i][p];
      out[base + p] = s / m;
    }
  }
  return out;
}

/* every second frame, as the trainer did (STEP=2) */
export function subsample(frames, step = 2) {
  const out = [];
  for (let i = 0; i < frames.length; i += step) out.push(frames[i]);
  return out;
}

export function buildFeatures(frames, step = 2) {
  const seq = subsample(frames, step);
  if (seq.length < 2) return null;
  const repaired = fillMissing(seq);
  if (!repaired || repaired.length < 1) return null;
  return chunkFeatures(repaired);
}
