/* WESAL — typing-to-speech chat.
 *
 * Everything runs on the device: the text never leaves the page, the voice is
 * the phone's own Arabic TTS. No network calls, no storage on a server.
 */

const el = (id) => document.getElementById(id);

const state = {
  rate: 1,
  voice: null,
  voices: [],
  speaking: null,
  unlocked: false,
  hasArabic: true,
};

/* ---------------- voices ---------------- */

function pickVoice() {
  state.voices = speechSynthesis.getVoices() || [];
  const arabic = state.voices.filter((v) => /^ar/i.test(v.lang));
  state.voice =
    arabic.find((v) => /^ar[-_]EG/i.test(v.lang)) ||
    arabic[0] ||
    null;
  state.hasArabic = arabic.length > 0;
}

/* a short, quiet note in the moment it is needed — never a permanent banner */
let toastTimer = null;
function toast(msg) {
  const t = el('toast');
  if (!t) return;
  t.textContent = msg;
  t.hidden = false;
  requestAnimationFrame(() => t.classList.add('show'));
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    t.classList.remove('show');
    setTimeout(() => { t.hidden = true; }, 220);
  }, 4200);
}

speechSynthesis.onvoiceschanged = pickVoice;

/* ---------------- speaking ---------------- */

/* the waveform mirrors the real speech state, nothing else */
function buildWave() {
  const box = el('wave');
  if (!box || box.childElementCount) return;
  const N = 34;
  for (let i = 0; i < N; i++) {
    const b = document.createElement('i');
    const mid = 1 - Math.abs(i - (N - 1) / 2) / ((N - 1) / 2);
    b.style.height = (0.7 + mid * 7.2).toFixed(2) + 'rem';
    b.style.width = (0.28 + mid * 0.26).toFixed(2) + 'rem';
    b.style.animationDelay = (-(i * 61) % 900) + 'ms';
    b.style.animationDuration = (700 + ((i * 37) % 420)) + 'ms';
    box.appendChild(b);
  }
}

function setWave(on) {
  const box = el('wave');
  if (box) box.classList.toggle('on', !!on);
}

function speak(text, bubble) {
  if (!text) return;
  if (!state.hasArabic) {
    toast('مفيش صوت عربي على الجهاز ده — جرّب تنزّل صوت عربي من إعدادات الجهاز.');
  }
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = state.voice ? state.voice.lang : 'ar-EG';
  if (state.voice) u.voice = state.voice;
  u.rate = state.rate;
  if (bubble) {
    bubble.classList.add('speaking');
    state.speaking = bubble;
  }
  const done = () => {
    if (bubble) bubble.classList.remove('speaking');
    if (state.speaking === bubble) state.speaking = null;
    setWave(false);
  };
  u.onstart = () => setWave(true);
  u.onend = done;
  u.onerror = done;
  setWave(true);
  speechSynthesis.speak(u);
}

/* one tap anywhere unlocks the phone's audio policy */
function unlockOnce() {
  if (state.unlocked) return;
  state.unlocked = true;
  try {
    const u = new SpeechSynthesisUtterance(' ');
    u.volume = 0;
    u.lang = 'ar-EG';
    speechSynthesis.speak(u);
    speechSynthesis.cancel();
  } catch (e) {}
  window.removeEventListener('pointerdown', unlockOnce);
}

/* ---------------- chat ---------------- */

function addBubble(text, speakNow) {
  const empty = el('empty');
  if (empty) empty.remove();

  const row = document.createElement('div');
  row.className = 'bubble';
  const p = document.createElement('div');
  p.className = 'txt';
  p.textContent = text;
  const btn = document.createElement('button');
  btn.className = 'replay';
  btn.type = 'button';
  btn.setAttribute('aria-label', 'انطق تاني');
  btn.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M11 5 6 9H3v6h3l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/></svg>';
  btn.onclick = () => speak(text, row);
  row.append(p, btn);
  el('chat').appendChild(row);
  el('chat').scrollTop = el('chat').scrollHeight;
  if (speakNow) speak(text, row);
  return row;
}

function send() {
  const input = el('input');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  input.style.height = 'auto';
  addBubble(text, true);
}

/* ---------------- wiring ---------------- */

window.addEventListener('DOMContentLoaded', () => {
  pickVoice();
  buildWave();
  window.addEventListener('pointerdown', unlockOnce);

  el('composer').addEventListener('submit', (e) => {
    e.preventDefault();
    send();
  });

  el('input').addEventListener('input', (e) => {
    const t = e.target;
    t.style.height = 'auto';
    t.style.height = Math.min(t.scrollHeight, 220) + 'px';
  });

  el('input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  });

  document.querySelectorAll('.speed-pill').forEach((b) => {
    b.addEventListener('click', () => {
      document.querySelectorAll('.speed-pill').forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      state.rate = parseFloat(b.dataset.rate);
    });
  });

  el('clear').addEventListener('click', () => {
    speechSynthesis.cancel();
    setWave(false);
    el('chat').innerHTML = '<p class="empty" id="empty">مفيش كلام لسه.<br />اكتب تحت ودوس «انطق».</p>';
  });

  el('input').focus();

  // design review only: sample bubbles, nothing is spoken
  if (new URLSearchParams(location.search).get('demo') === '1') {
    addBubble('صباح الخير، اسمي محمود', false);
    addBubble('لو سمحت عايز أروح المستشفى', false);
    el('input').value = 'ممكن تساعدني؟';
  }
});

/* offline after the first load */
if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('sw.js').catch(() => {});
  });
}
