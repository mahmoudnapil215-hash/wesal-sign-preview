/* WESAL — sign translator engine (ESL-55 build).
 *
 * camera -> MediaPipe pose (33) + hands (21 x 2) per frame ->
 * time-based sign window -> 10 time chunks x 75 points x (x,y,z,presence) ->
 * random forest (exported by the trainer) -> gate -> speech + log.
 *
 * Feature layout, in this exact order (chunk-major):
 *   for chunk in 0..9: for point in 0..74: x, y, z, presence
 *   points 0..32 = pose, 33..53 = left hand, 54..74 = right hand
 * A frame with no pose / no hand is interpolated from the nearest valid
 * frames before the chunk average; its presence stays 0.
 */

import { FilesetResolver, HandLandmarker, PoseLandmarker } from './assets/vision_bundle.mjs';
import { initVoice, playSign, stopVoice, hasClip } from './voice.js';
import { buildFeatures, PER_FRAME } from './features.js';

const WINDOW_MS = 2400;              // longest window kept for one sign
const MOTION_ON = 0.005;             // smoothed mean landmark speed that starts a sign
const MOTION_OFF_MS = 180;           // a short still beat ends the sign
const NO_HAND_MS = 600;
const LIVE_EVAL_MS = 90;             // re-check while the sign is still moving
const MIN_FRAMES = 8;                // ~0.6 s at the app's 15 fps feature rate
const REPEAT_MS = 2200;

const el = (id) => document.getElementById(id);

const state = {
  model: null,
  classMap: null,
  pose: null,
  hands: null,
  running: false,
  buffer: [],
  lastHandAt: 0,
  segmentOpen: false,
  lastMotionAt: 0,
  lastClassifiedAt: 0,
  lastLabel: null,
  lastSpokenAt: 0,
  speaking: false,
  log: [],
  word: null,
  segmentStart: 0,
  delivered: false,
  lastEval: 0,
  latency: null,
  onsetAt: null,
  motionEma: 0,
  facing: 'user',
  stream: null,
  status: { cam: '—', fallback: '', size: '—', fps: 0, pose: '—', hands: '—', seen: 0, err: '' },
  windows: [],
  windowMs: 800,
};

/* ---------------- model + labels ---------------- */

async function loadModel() {
  const [model, classMap] = await Promise.all([
    fetch('./model.json').then((r) => r.json()),
    fetch('./class_map.json').then((r) => r.json()),
  ]);
  const byLatin = {};
  for (const c of classMap.classes) byLatin[c.latin] = c;
  return { model, classMap, byLatin };
}

/* the trainer's reference implementation, copied unchanged */
function proba(model, x) {
  const nC = model.classes.length;
  const p = new Array(nC).fill(0);
  for (const tree of model.trees) {
    let n = 0;
    while (tree.left[n] !== -1) {
      n = x[tree.feature[n]] <= tree.threshold[n] ? tree.left[n] : tree.right[n];
    }
    const leaf = tree.leaf[n];
    for (let c = 0; c < nC; c++) p[c] += leaf[c];
  }
  for (let c = 0; c < nC; c++) p[c] /= model.trees.length;
  return p;
}

function predict(model, x) {
  const p = proba(model, x);
  const order = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
  const [top, i1] = order[0], [second, i2] = order[1];
  const g = model.gate;
  return {
    sign: model.classes[i1], confidence: top,
    runnerUp: model.classes[i2], runnerUpConfidence: second,
    passesGate: top >= g.threshold && (top - second) >= g.margin,
  };
}

function recognizeWindows(model, windows) {
  const g = model.gate, need = g.agree_windows || 1;
  const seq = windows.map((w) => predict(model, w)).filter((r) => r.passesGate);
  for (let i = 0; i + need <= seq.length; i++) {
    const slice = seq.slice(i, i + need);
    if (slice.every((r) => r.sign === slice[0].sign)) {
      return { speak: true, sign: slice[0].sign, confidence: slice[0].confidence };
    }
  }
  return { speak: false };
}

/* ---------------- per-frame capture ---------------- */

function frameRow(poseLm, handLms, handNames) {
  const row = new Float32Array(PER_FRAME);
  if (poseLm) {
    for (let i = 0; i < 33; i++) {
      const p = poseLm[i];
      const o = i * 4;
      row[o] = p.x; row[o + 1] = p.y; row[o + 2] = p.z;
      row[o + 3] = p.visibility === undefined ? 1 : p.visibility;
    }
  }
  const put = (lm, base) => {
    for (let i = 0; i < 21; i++) {
      const p = lm[i];
      const o = (base + i) * 4;
      row[o] = p.x; row[o + 1] = p.y; row[o + 2] = p.z;
      row[o + 3] = 1;
    }
  };
  // the trainer used MediaPipe's detection order, not anatomical handedness
  for (let h = 0; h < Math.min(2, handLms.length); h++) put(handLms[h], 33 + h * 21);
  return row;
}

/* ---------------- decision ---------------- */

function decide(frames, pred) {
  const withHands = frames.filter((f) => f.hands > 0).length / frames.length;
  if (withHands < 0.35) return { ok: false, why: 'nohand' };
  if (!pred.speak) return { ok: false, why: 'gate' };
  const entry = state.byLatin[pred.sign];
  if (!entry) return { ok: false, why: 'gate' };
  if (entry.status !== 'ok') return { ok: false, why: 'gate' }; // not confirmed by a signer yet
  return { ok: true, label: entry.arabic, latin: pred.sign };
}

/* ---------------- voice + log ---------------- */

function speak(label, latin) {
  // the sound comes from the recorded-clip library; no clip, no sound
  const started = playSign(latin,
    () => { state.speaking = true; paintSpeaking(); },
    () => { state.speaking = false; paintSpeaking(); renderLog(); });
  state.speaking = started;
  paintSpeaking();
}

function stopSpeaking() {
  stopVoice();
  state.speaking = false;
  paintSpeaking();
  renderLog();
}

function addLog(row) {
  if (row.type === 'silent' && state.log.length && state.log[state.log.length - 1].type === 'silent') return;
  state.log.push(row);
  renderLog();
}

const ICON = {
  speaker: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M11 5 6 9H3v6h3l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/></svg>',
  mute: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M11 5 6 9H3v6h3l5 4z"/><path d="m16 9 5 6M21 9l-5 6"/></svg>',
};

function bars(n) {
  let s = '';
  for (let i = 0; i < n; i++) s += '<i></i>';
  return s;
}

function renderLog() {
  const box = el('log');
  if (!box) return;
  box.innerHTML = '';
  state.log.forEach((r, i) => {
    const isNow = i === state.log.length - 1 && r.type === 'word' && state.speaking;
    const d = document.createElement('div');
    if (r.type === 'silent') {
      d.className = 'row silent';
      d.innerHTML = `<div><div class="txt">ساكت، مش متأكد</div>
        <div class="sub">مفيش تخمين، مستني إشارة واضحة</div></div>
        <span class="spk">${ICON.mute}</span>`;
    } else if (isNow) {
      d.className = 'row now';
      d.innerHTML = `<div class="left"><span class="chip"><span class="wave on">${bars(10)}</span>بيتكلم دلوقتي</span></div>
        <div style="display:flex;align-items:center;gap:1.4rem"><span class="txt">${r.text}</span><span class="spk">${ICON.speaker}</span></div>`;
    } else {
      d.className = 'row';
      d.innerHTML = `<span class="txt">${r.text}</span><span class="spk">${ICON.speaker}</span>`;
    }
    box.appendChild(d);
  });
  box.scrollTop = box.scrollHeight;
}

function paintSpeaking() {
  const chip = el('speaking-chip');
  if (!chip) return;
  chip.style.opacity = state.speaking ? '1' : '0.45';
  const wave = chip.querySelector('.wave');
  if (wave) wave.classList.toggle('on', state.speaking);
}

/* ---------------- camera + loop ---------------- */

function setStatus() {
  const st = state.status;
  const box = el('status');
  if (!box) return;
  const line1 = `كاميرا: ${st.cam}${st.fallback ? ' (' + st.fallback + ')' : ''} · ${st.size} · ${st.fps} ف/ث`;
  const line2 = `موديلات: pose ${st.pose} / hand ${st.hands} · إيد: ${st.seen}`;
  const line3 = st.err ? `خطأ: ${st.err}` : '';
  box.textContent = [line1, line2, line3].filter(Boolean).join('\n');
  box.classList.toggle('err', !!st.err);
}

function fail(where, e) {
  state.status.err = `${where}: ${e && e.message ? e.message : e}`;
  setStatus();
}

async function startEngine() {
  try {
    const { model, classMap, byLatin } = await loadModel();
    state.model = model; state.classMap = classMap; state.byLatin = byLatin;
    state.status.model = 'ok';
  } catch (e) { fail('موديل', e); throw e; }

  const hasGL = (() => {
    try { return !!document.createElement('canvas').getContext('webgl2'); } catch (e) { return false; }
  })();

  let fileset;
  try {
    fileset = await FilesetResolver.forVisionTasks('./assets/wasm');
  } catch (e) { fail('wasm', e); throw e; }

  const makePose = (delegate) => PoseLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: './assets/pose_landmarker.task', delegate },
    runningMode: 'VIDEO', numPoses: 1,
    minPoseDetectionConfidence: 0.3, minPosePresenceConfidence: 0.3, minTrackingConfidence: 0.3,
  });
  const makeHands = (delegate) => HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: './assets/hand_landmarker.task', delegate },
    runningMode: 'VIDEO', numHands: 2,
    minHandDetectionConfidence: 0.3, minHandPresenceConfidence: 0.3, minTrackingConfidence: 0.3,
  });

  const order = hasGL ? ['GPU', 'CPU'] : ['CPU'];
  for (const d of order) {
    try {
      state.pose = await makePose(d);
      state.hands = await makeHands(d);
      state.status.pose = 'ok'; state.status.hands = 'ok';
      state.status.delegate = d;
      break;
    } catch (e) {
      state.status.pose = 'فشل'; state.status.hands = 'فشل';
      fail('تحميل الموديل (' + d + ')', e);
    }
  }
  if (!state.pose || !state.hands) throw new Error('الموديلات مش اشتغلت');

  // camera: preferred facing first, then any camera
  let stream = null;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: state.facing, width: { ideal: 720 }, height: { ideal: 1280 } },
      audio: false,
    });
  } catch (e) {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      state.status.fallback = 'أي كاميرا متاحة';
    } catch (e2) {
      state.status.cam = 'مقفولة';
      fail('الكاميرا', e2);
      throw e2;
    }
  }
  state.stream = stream;
  widen(stream);

  const video = el('video');
  video.srcObject = stream;
  try { await video.play(); } catch (e) { /* autoplay blocked; muted inline usually passes */ }

  // wait for real dimensions before drawing
  await new Promise((resolve) => {
    if (video.videoWidth > 0) return resolve();
    const t = setTimeout(resolve, 4000);
    video.addEventListener('loadedmetadata', () => { clearTimeout(t); resolve(); }, { once: true });
  });

  const track = stream.getVideoTracks()[0];
  state.status.cam = 'مفتوحة';
  state.videoW = video.videoWidth; state.videoH = video.videoHeight;
  state.status.size = video.videoWidth ? `${video.videoWidth}×${video.videoHeight}` : 'بدون أبعاد';
  state.status.track = track ? (track.label || 'camera') : '—';
  if (!video.videoWidth) state.status.err = 'الفيديو مش بيبعت أبعاد';
  setStatus();

  state.running = true;
  el('cam-pill').classList.remove('off');
  loop(video);
}

function loop(video) {
  const canvas = el('overlay');
  const ctx = canvas.getContext('2d');
  let lastVideoTime = -1;
  let frameNo = 0;
  const tick = () => {
    if (!state.running) return;
    const r = video.getBoundingClientRect();
    if (canvas.width !== Math.round(r.width) || canvas.height !== Math.round(r.height)) {
      canvas.width = Math.round(r.width); canvas.height = Math.round(r.height);
    }
    const now = performance.now();
    let pose = null, hands = null;
    if (video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      frameNo++;
      // the trainer fed every second frame to MediaPipe (STEP=2); match it
      if (frameNo % 2 === 0) {
        try { pose = state.pose.detectForVideo(video, now); } catch (e) {}
        try { hands = state.hands.detectForVideo(video, now); } catch (e) {}
      }
    }
    handleFrame(pose, hands, now);
    state.status.seen = (state.lastHands ? state.lastHands.length : 0);
    state.frames = (state.frames || 0) + 1;
    if (!state.fpsAt) state.fpsAt = now;
    if (now - state.fpsAt > 1000) {
      state.status.fps = Math.round((state.frames * 1000) / (now - state.fpsAt));
      state.frames = 0; state.fpsAt = now;
      setStatus();
    }
    draw(ctx, canvas, pose, hands, now);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function handleFrame(poseRes, handRes, now) {
  const poseLm = poseRes && poseRes.landmarks && poseRes.landmarks.length ? poseRes.landmarks[0] : null;
  const handLms = (handRes && handRes.landmarks) || [];
  const names = handLms.map((_, i) => {
    const h = (handRes.handedness || handRes.handednesses || [])[i];
    return h && h[0] ? h[0].categoryName : (i === 0 ? 'Right' : 'Left');
  });
  const row = frameRow(poseLm, handLms, names);
  state.lastPose = poseLm; state.lastHands = handLms;
  ingest(row, handLms.length, now);
}

/* everything after landmark detection, shared by the camera and the offline replay */
function ingest(row, handCount, now) {
  state.buffer.push({ t: now, row, hands: handCount });
  while (state.buffer.length && now - state.buffer[0].t > WINDOW_MS) state.buffer.shift();

  if (handCount > 0) state.lastHandAt = now;

  let motion = 0;
  if (state.buffer.length > 1) {
    const a = state.buffer[state.buffer.length - 2].row;
    const b = state.buffer[state.buffer.length - 1].row;
    let s = 0, n = 0;
    for (let i = 0; i < PER_FRAME; i += 4) {
      if (a[i + 3] > 0.5 && b[i + 3] > 0.5) { s += Math.abs(b[i] - a[i]) + Math.abs(b[i + 1] - a[i + 1]); n += 2; }
    }
    motion = n ? s / n : 0;
  }
  state.motionEma = 0.35 * motion + 0.65 * state.motionEma;

  if (state.motionEma > MOTION_ON) {
    if (!state.segmentOpen) {
      state.segmentOpen = true;
      state.segmentStart = now;
      state.delivered = false;
      state.onsetAt = now;
      state.windows = [];
    }
    state.lastMotionAt = now;
  }

  if (handCount === 0 && now - state.lastHandAt > NO_HAND_MS) {
    setWord(null, 'nohand');
    return;
  }

  if (state.segmentOpen) {
    const still = now - state.lastMotionAt > MOTION_OFF_MS;
    const long = now - state.segmentStart > WINDOW_MS;
    if (!still && !long && now - state.lastEval >= LIVE_EVAL_MS) {
      state.lastEval = now;
      classifyWindow(now, true);
    }
    if ((still || long) && now - state.lastClassifiedAt > 300) {
      state.segmentOpen = false;
      state.lastClassifiedAt = now;
      classifyWindow(now, false);
    }
  }
}

function classifyWindow(now, live) {
  const span = state.windowMs;
  let frames = state.buffer.filter((f) => f.t >= now - span);
  if (frames.length < MIN_FRAMES) frames = state.buffer.slice(-MIN_FRAMES);
  if (frames.length < MIN_FRAMES) return;
  const feat = buildFeatures(frames.map((f) => f.row), 1);
  if (!feat) return;

  state.windows.push(feat);
  if (state.windows.length > 6) state.windows.shift();

  const res = recognizeWindows(state.model, state.windows);
  state.lastPred = { sign: res.speak ? res.sign : null, conf: res.confidence ? Math.round(res.confidence * 1000) / 1000 : null, speak: res.speak };
  if (!res.speak) {
    if (!live) {
      setWord(null, 'unsure');
      addLog({ type: 'silent', t: now });
    }
    return;
  }
  const entry = state.byLatin[res.sign];
  const usable = entry && entry.status === 'ok';
  if (!usable) { if (!live) addLog({ type: 'silent', t: now }); return; }

  const label = entry.arabic;
  const repeat = label === state.lastLabel && now - state.lastSpokenAt < REPEAT_MS;
  setWord(label, 'read');
  if (state.latency === null && state.onsetAt) state.latency = Math.round(now - state.onsetAt);
  if (!repeat) {
    state.lastLabel = label;
    state.lastSpokenAt = now;
    addLog({ type: 'word', text: label, t: now });
    speak(label, res.sign);
  }
}

function setWord(word, why) {
  state.word = word;
  const w = el('word'), cap = el('cap');
  if (!w) return;
  if (word) {
    w.textContent = word; w.classList.remove('empty'); cap.textContent = 'الإشارة اتقرأت';
  } else {
    w.classList.add('empty');
    if (why === 'nohand') { w.textContent = 'مش شايف الإيد'; cap.textContent = 'الإشارة'; }
    else { w.textContent = 'ساكت، مش متأكد'; cap.textContent = 'الإشارة'; }
  }
}

/* ---------------- drawing ---------------- */

const HAND_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

function draw(ctx, canvas, poseRes, handRes, now) {
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (!W) return;

  const mirror = state.facing === 'user';
  const vw = state.videoW || 0, vh = state.videoH || 0;
  let ox = 0, oy = 0, dw = W, dh = H;
  if (vw && vh && !window.__demoHands) {
    const sc = Math.min(W / vw, H / vh);
    dw = vw * sc; dh = vh * sc;
    ox = (W - dw) / 2; oy = (H - dh) / 2;
  }
  const hands = (handRes && handRes.landmarks) || (window.__demoHands || []);
  for (const lm of hands) {
    ctx.strokeStyle = 'rgba(226,228,234,0.75)';
    ctx.lineWidth = Math.max(1, W * 0.0022);
    for (const [a, b] of HAND_EDGES) {
      ctx.beginPath();
      ctx.moveTo(ox + (mirror ? 1 - lm[a].x : lm[a].x) * dw, oy + lm[a].y * dh);
      ctx.lineTo(ox + (mirror ? 1 - lm[b].x : lm[b].x) * dw, oy + lm[b].y * dh);
      ctx.stroke();
    }
    for (const p of lm) {
      ctx.beginPath();
      ctx.arc((1 - p.x) * W, p.y * H, Math.max(1.6, W * 0.005), 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(245,246,250,0.95)';
      ctx.fill();
    }
  }
}

/* ---------------- wiring ---------------- */

function show(screen) {
  document.querySelectorAll('.screen').forEach((s) => s.classList.remove('active'));
  el(screen).classList.add('active');
  if (screen === 's2') renderLog();
}

const DEMO_LOG = ['صباح الخير', 'أنا', 'اسمي', 'عايز', null, 'معلش', 'لو سمحت', 'شكرًا', 'تمام', 'لحظة', 'مياه'];

window.addEventListener('DOMContentLoaded', async () => {
  await initVoice();
  el('flip').onclick = flipCamera;
  el('to-log').onclick = () => show('s2');
  el('back2').onclick = () => show('s1');
  el('back3').onclick = () => show('s1');
  el('stop1').onclick = stopSpeaking;
  el('stop2').onclick = stopSpeaking;
  el('clear-log').onclick = () => { state.log = []; renderLog(); };
  el('retry').onclick = () => { show('s1'); startIfNeeded(); };
  el('type-word').onclick = () => {
    const w = prompt('اكتب الكلمة');
    if (w) addLog({ type: 'word', text: w, t: performance.now() });
  };
  el('info').onclick = () => show('s3');

  // mobile browsers block sound until the page has had one tap; unlock on the
  // first touch so the clip for a sign plays the moment it is recognised
  const unlock = () => {
    try {
      const a = new Audio('data:audio/mp4;base64,AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDEAAAAIZnJlZQAAAu1tZGF0AAACrgYF//+q3EXpvebZSLeWLNgg2SPu73gyNjQgLSBjb3JlIDE2NCByMzEwOCAzMWUxOWY5IC0gSC4yNjQvTVBFRy00IEFWQyBjb2RlYyAtIENvcHlsZWZ0IDIwMDMtMjAyMyAtIGh0dHA6Ly93d3cudmlkZW9sYW4ub3JnL3gyNjQuaHRtbCAtIG9wdGlvbnM6IGNhYmFjPTEgcmVmPTMgZGVibG9jaz0xOjA6MCBhbmFseXNlPTB4MzoweDExMyBtZT1oZXggc3VibWU9NyBwc3k9MSBwc3lfcmQ9MS4wMDowLjAwIG1peGVkX3JlZj0xIG1lcmFuZ2U9MSBtaW5fa2V5X2ludD0yNCA');
      a.volume = 0;
      a.play().catch(() => {});
    } catch (e) {}
    window.removeEventListener('pointerdown', unlock);
  };
  window.addEventListener('pointerdown', unlock);

  const q = new URLSearchParams(location.search);
  if (q.get('demo') === '1') {
    state.log = DEMO_LOG.map((t) => ({ type: t === null ? 'silent' : 'word', text: t, t: 0 }));
    state.word = 'مياه';
    el('word').textContent = 'مياه';
    el('word').classList.remove('empty');
    state.speaking = true;
    paintSpeaking();
    // design review only: sample numbers so the strip is visible in the mock
    state.status = { cam: 'مفتوحة', fallback: '', size: '720×1280', fps: 30,
                     pose: 'ok', hands: 'ok', seen: 1, err: '' };
    setStatus();
    renderLog();
  }
  const forced = q.get('screen');
  if (q.get('sim') === '1') { startSim(); return; }
  if (forced === '2') show('s2');
  else if (forced === '3') show('s3');
  else if (q.get('demo') === '1') startDemoCanvas();
  else startIfNeeded();
});

/* design-review canvas: a hand skeleton plus the scanning beam, no camera */
function startDemoCanvas() {
  const canvas = el('overlay');
  const ctx = canvas.getContext('2d');
  window.__demoHands = [[
    [0.50, 0.62], [0.46, 0.55], [0.43, 0.50], [0.41, 0.46], [0.39, 0.43],
    [0.50, 0.47], [0.50, 0.40], [0.50, 0.36], [0.50, 0.33],
    [0.55, 0.47], [0.57, 0.40], [0.58, 0.36], [0.59, 0.33],
    [0.60, 0.49], [0.63, 0.43], [0.65, 0.40], [0.66, 0.37],
    [0.65, 0.53], [0.69, 0.49], [0.71, 0.47], [0.72, 0.45],
  ].map(([x, y]) => ({ x: 0.5 + (x - 0.5) * 0.72, y: 0.53 + (y - 0.53) * 0.72 }))];
  const tick = () => {
    const r = canvas.getBoundingClientRect();
    if (canvas.width !== Math.round(r.width)) { canvas.width = Math.round(r.width); canvas.height = Math.round(r.height); }
    draw(ctx, canvas, null, null, performance.now());
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

window.__wesal = state;

let started = false;
async function startIfNeeded() {
  if (started) return;
  started = true;
  try {
    await startEngine();
  } catch (e) {
    fail('بدء التشغيل', e);
    el('cam-pill').classList.add('off');
    el('cam-pill').lastChild.textContent = ' الكاميرا مقفولة';
  }
}

/* offline replay of a recorded sign: drives the same decision path with real
   landmark rows and reports how long it took from first motion to the word. */
async function startSim() {
  const { model, classMap, byLatin } = await loadModel();
  state.model = model; state.byLatin = byLatin;
  const sim = await fetch('./sim_mafish.json').then((r) => r.json());
  const report = (m) => { try { fetch('/report', { method: 'POST', body: m }); } catch (e) {} };
  let i = 0;
  const timer = setInterval(() => {
    if (i >= sim.rows.length) {
      clearInterval(timer);
      report('SIM done latency=' + state.latency + 'ms word=' + state.word + ' pred=' + JSON.stringify(state.lastPred) + ' buf=' + state.buffer.length + ' log=' + state.log.map(r => r.text || '·').join(','));
      return;
    }
    ingest(Float32Array.from(sim.rows[i]), 1, performance.now());
    i++;
  }, sim.step_ms);
  setTimeout(() => { report('SIM timeout latency=' + state.latency + ' word=' + state.word); }, 8000);
}

/* switch between the front and the back camera, starting the sign fresh */

/* nothing from the old camera may leak into the next sign */

/* keep the selfie-mirror class in sync with the active camera */
function widen(stream) {
  const card = el('cam-card');
  if (card) card.classList.toggle('front', state.facing === 'user');
}

/* switch between the front and the back camera, starting the sign fresh */
async function flipCamera() {
  if (!state.stream) return;
  state.facing = state.facing === 'user' ? 'environment' : 'user';
  try {
    state.stream.getTracks().forEach((t) => t.stop());
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: state.facing, width: { ideal: 720 }, height: { ideal: 1280 } },
      audio: false,
    });
    state.stream = stream;
    widen(stream);
    const video = el('video');
    video.srcObject = stream;
    await video.play();
    resetForNewCamera();
  } catch (e) {
    state.facing = state.facing === 'user' ? 'environment' : 'user';
  }
}

/* nothing from the old camera may leak into the next sign */
function resetForNewCamera() {
  state.buffer = [];
  state.windows = [];
  state.segmentOpen = false;
  state.segmentStart = 0;
  state.lastMotionAt = 0;
  state.lastClassifiedAt = 0;
  state.lastLabel = null;
  state.onsetAt = null;
  state.latency = null;
  state.motionEma = 0;
  state.word = null;
  const w = el('word');
  if (w) { w.textContent = 'مستني إشارة'; w.classList.add('empty'); }
  const cap = el('cap');
  if (cap) cap.textContent = 'الإشارة';
}

