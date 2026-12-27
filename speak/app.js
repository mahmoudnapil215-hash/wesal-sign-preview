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
};

/* ---------------- voices ---------------- */

function pickVoice() {
  state.voices = speechSynthesis.getVoices() || [];
  const arabic = state.voices.filter((v) => /^ar/i.test(v.lang));
  state.voice =
    arabic.find((v) => /^ar[-_]EG/i.test(v.lang)) ||
    arabic[0] ||
    null;
  el('warn').hidden = arabic.length > 0;
}

speechSynthesis.onvoiceschanged = pickVoice;

/* ---------------- speaking ---------------- */

function speak(text, bubble) {
  if (!text) return;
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
  };
  u.onend = done;
  u.onerror = done;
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
