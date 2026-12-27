/* WESAL — the voice path, kept separate from recognition.
 *
 * The app speaks from a library of recorded clips: one audio file per sign,
 * named after the class in class_map.json (latin), listed in audio/manifest.json:
 *
 *   { "clips": { "3amel eh": "3amel-eh.m4a", "3ieb": "3ieb.m4a" } }
 *
 * No clip, no sound. Nothing is synthesised here on purpose: the sound has to
 * be a real recorded voice, so an empty library means the app stays quiet.
 */

let manifest = null;
let current = null;

export async function initVoice() {
  try {
    manifest = await fetch('./audio/manifest.json').then((r) => r.json());
  } catch (e) {
    manifest = { clips: {} };
  }
  return manifest;
}

export function hasClip(latin) {
  return !!(manifest && manifest.clips && manifest.clips[latin]);
}

export function clipCount() {
  return manifest && manifest.clips ? Object.keys(manifest.clips).length : 0;
}

/* Plays the clip for this sign. Returns false when the library has none,
   so the caller can leave the speaking indicator off instead of faking it. */
export function playSign(latin, onStart, onEnd) {
  stopVoice();
  if (!hasClip(latin)) return false;
  const a = new Audio('./audio/' + encodeURIComponent(manifest.clips[latin]));
  a.preload = 'auto';
  current = a;
  a.onplaying = () => onStart && onStart();
  a.onended = () => { current = null; onEnd && onEnd(); };
  a.onerror = () => { current = null; onEnd && onEnd(); };
  a.play().catch(() => { current = null; onEnd && onEnd(); });
  return true;
}

export function stopVoice() {
  if (current) {
    try { current.pause(); current.currentTime = 0; } catch (e) {}
    current = null;
  }
}
