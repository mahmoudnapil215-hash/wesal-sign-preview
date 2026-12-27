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

const WINDOW_MS = 2400;              // time one sign window covers
const MOTION_ON = 0.010;
const MOTION_OFF_MS = 340;
const NO_HAND_MS = 600;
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

/* the trainer's reference implementation, unchanged */
function forestPredict(model, x) {
  const nC = model.classes.length;
  const proba = new Array(nC).fill(0);
  for (const tree of model.trees) {
    let node = 0;
    while (tree.left[node] !== -1) {
      node = x[tree.feature[node]] <= tree.threshold[node] ? tree.left[node] : tree.right[node];
    }
    const leaf = tree.leaf[node];
    for (let c = 0; c < nC; c++) proba[c] += leaf[c];
  }
  for (let c = 0; c < nC; c++) proba[c] /= model.trees.length;
  const order = proba.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
  const [top, i1] = order[0], [second, i2] = order[1];
  const speak = top >= model.gate.threshold && (top - second) >= model.gate.margin;
  return { sign: model.classes[i1], confidence: top, runnerUp: model.classes[i2], speak };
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

async function startEngine() {
  const { model, classMap, byLatin } = await loadModel();
  state.model = model; state.classMap = classMap; state.byLatin = byLatin;
  const fileset = await FilesetResolver.forVisionTasks('./assets/wasm');
  const mk = async (kind, path, delegate) => {
    const base = { modelAssetPath: path, delegate };
    if (kind === 'pose') {
      return PoseLandmarker.createFromOptions(fileset, {
        baseOptions: base, runningMode: 'VIDEO', numPoses: 1,
        minPoseDetectionConfidence: 0.3, minPosePresenceConfidence: 0.3, minTrackingConfidence: 0.3,
      });
    }
    return HandLandmarker.createFromOptions(fileset, {
      baseOptions: base, runningMode: 'VIDEO', numHands: 2,
      minHandDetectionConfidence: 0.3, minHandPresenceConfidence: 0.3, minTrackingConfidence: 0.3,
    });
  };
  for (const d of ['GPU', 'CPU']) {
    try {
      state.pose = await mk('pose', './assets/pose_landmarker.task', d);
      state.hands = await mk('hands', './assets/hand_landmarker.task', d);
      break;
    } catch (e) { state.pose = null; state.hands = null; }
  }
  if (!state.pose) throw new Error('landmarkers unavailable');

  const video = el('video');
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: 'user', width: { ideal: 720 }, height: { ideal: 1280 } }, audio: false,
  });
  video.srcObject = stream;
  await video.play();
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
  state.buffer.push({ t: now, row, hands: handLms.length, poseLm, handLms, names });
  while (state.buffer.length && now - state.buffer[0].t > WINDOW_MS + 1200) state.buffer.shift();

  if (handLms.length > 0) state.lastHandAt = now;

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
  if (motion > MOTION_ON) { state.segmentOpen = true; state.lastMotionAt = now; }

  if (handLms.length === 0 && now - state.lastHandAt > NO_HAND_MS) {
    setWord(null, 'nohand');
    return;
  }
  if (state.segmentOpen && now - state.lastMotionAt > MOTION_OFF_MS && now - state.lastClassifiedAt > 900) {
    state.segmentOpen = false;
    state.lastClassifiedAt = now;
    classifyWindow(now);
  }
}

function classifyWindow(now) {
  const frames = state.buffer.filter((f) => f.t >= state.lastMotionAt - WINDOW_MS && f.t <= state.lastMotionAt);
  if (frames.length < 10) return;  // the 10-chunk layout needs a real window
  const feat = buildFeatures(frames.map((f) => f.row), 1); // frames are already every 2nd
  if (!feat) return;
  const pred = forestPredict(state.model, feat);
  const d = decide(frames, pred);
  if (d.ok) {
    const repeat = d.label === state.lastLabel && now - state.lastSpokenAt < REPEAT_MS;
    setWord(d.label, 'read');
    if (!repeat) {
      state.lastLabel = d.label;
      state.lastSpokenAt = now;
      addLog({ type: 'word', text: d.label, t: now });
      speak(d.label, pred.sign);
    }
  } else {
    setWord(null, d.why === 'nohand' ? 'nohand' : 'unsure');
    addLog({ type: 'silent', t: now });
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

  const demo = new URLSearchParams(location.search).get('demo') === '1';
  const phase = (now % 2600) / 2600;
  const y = demo ? H * 0.52 : H * (0.30 + 0.36 * (0.5 - 0.5 * Math.cos(phase * Math.PI * 2)));
  const alpha = state.segmentOpen ? 0.95 : 0.45;
  const g = ctx.createLinearGradient(0, y, W, y);
  g.addColorStop(0, 'rgba(233,234,238,0)');
  g.addColorStop(0.18, `rgba(240,241,245,${alpha * 0.85})`);
  g.addColorStop(0.5, `rgba(255,255,255,${alpha})`);
  g.addColorStop(0.82, `rgba(240,241,245,${alpha * 0.85})`);
  g.addColorStop(1, 'rgba(233,234,238,0)');
  ctx.save();
  ctx.shadowColor = `rgba(224,226,232,${0.85 * alpha})`;
  ctx.shadowBlur = 30;
  ctx.strokeStyle = g;
  ctx.lineWidth = Math.max(1.6, W * 0.004);
  ctx.beginPath(); ctx.moveTo(W * 0.10, y); ctx.lineTo(W * 0.90, y); ctx.stroke();
  ctx.shadowBlur = 12;
  ctx.lineWidth = Math.max(0.8, W * 0.0016);
  ctx.beginPath(); ctx.moveTo(W * 0.20, y); ctx.lineTo(W * 0.80, y); ctx.stroke();
  ctx.restore();

  const hands = (handRes && handRes.landmarks) || (window.__demoHands || []);
  for (const lm of hands) {
    ctx.strokeStyle = 'rgba(226,228,234,0.75)';
    ctx.lineWidth = Math.max(1, W * 0.0022);
    for (const [a, b] of HAND_EDGES) {
      ctx.beginPath();
      ctx.moveTo((1 - lm[a].x) * W, lm[a].y * H);
      ctx.lineTo((1 - lm[b].x) * W, lm[b].y * H);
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
    renderLog();
  }
  const forced = q.get('screen');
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
    console.error('engine start failed', e);
    el('cam-pill').classList.add('off');
    el('cam-pill').lastChild.textContent = ' الكاميرا مقفولة';
    show('s3');
  }
}
