// Keeps the whole app on the phone so it opens with no internet. Your clothes are not here: they sit in the phone's own database.
const NAME = 'my-closet-d3b17590764b', SOON = ["./","trends.json","assets/index-BTd3OFpF.js","assets/index-CMM0YdgA.css","assets/instrument-sans-latin-wght-normal-C3if3YWj.woff2","assets/worker-CP-qMkZN.js","icon-180.png","icon-192.png","icon-512.png","manifest.webmanifest"], LATE = ["cutout-worker.js","vendor/ort.mjs","vendor/ort.wasm","vendor/u2netp.onnx"], url = f => new URL(f, registration.scope).href;
const fresh = f => new Request(url(f), { cache: 'reload' });
self.addEventListener('install', e => e.waitUntil(caches.open(NAME).then(c => c.addAll(SOON.map(fresh))).then(() => skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(caches.keys().then(async ks => { await Promise.all(ks.filter(k => k.startsWith('my-closet-') && k !== NAME).map(k => caches.delete(k))); await clients.claim(); })));
self.addEventListener('message', e => { if (e.data === 'save all') e.waitUntil((async () => { let m = 'saved'; try { const c = await caches.open(NAME); for (const f of [...SOON, ...LATE]) if (!await c.match(url(f))) await c.add(fresh(f)); } catch { m = 'not saved'; } for (const w of await clients.matchAll()) w.postMessage(m); })()); });
self.addEventListener('fetch', e => {
  const r = e.request, u = new URL(r.url); if (r.method !== 'GET' || !u.href.startsWith(registration.scope)) return;
  if (u.pathname.endsWith('/trends.json')) return e.respondWith(fetch(r).then(async a => { if (a.ok) (await caches.open(NAME)).put(url('trends.json'), a.clone()); return a; }).catch(() => caches.match(url('trends.json'))));
  if (r.mode === 'navigate') return e.respondWith(caches.match(url('./')).then(a => a || fetch(r)));
  e.respondWith(caches.match(r, { ignoreSearch: true }).then(a => a || fetch(r)));
});
