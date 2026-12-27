/* keeps the speak page working with no network after the first visit */
const CACHE = 'wesal-speak-v10';
const ASSETS = [
  './',
  './index.html',
  './style.css',
  './app.js',
  './assets/watermark.png',
  './assets/brand-mark.png',
  './fonts/SLXVc1nY6HkvangtZmpQdkhzfH5lkSscQyyS4J0.woff2',
  './fonts/SLXVc1nY6HkvangtZmpQdkhzfH5lkSscSCyS4J0.woff2',
  './fonts/SLXVc1nY6HkvangtZmpQdkhzfH5lkSscRiyS.woff2',
];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(ASSETS)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET') return;
  e.respondWith(
    caches.match(e.request).then((hit) => hit || fetch(e.request).then((res) => {
      const copy = res.clone();
      caches.open(CACHE).then((c) => c.put(e.request, copy)).catch(() => {});
      return res;
    }).catch(() => caches.match('./index.html')))
  );
});
