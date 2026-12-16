// Bypass the HTTP cache when a new shell is installed, so a warm PWA cannot mix generations.
const CACHE='catanBot-pwa-f7cc412da5e2';
const shell=['./','./index.html','./app.css','./app.js','./model.css','./view.css','./view.js','./view-data.js',
 './play.css','./play.js','./table-look.css','./table-look.js','./table-controls.css','./resource-icons.svg','./engine.js','./game-worker.js','./qa-bridge.js','./bots.json','./opponent-ranks.json','./models/planning-robust-evolution-70.json','./icon.svg','./icon-192.png','./icon-512.png','./manifest.webmanifest'];
self.addEventListener('install',event=>event.waitUntil(caches.open(CACHE).then(c=>c.addAll(shell.map(url=>new Request(url,{cache:'reload'})))).then(()=>self.skipWaiting())));
self.addEventListener('activate',event=>event.waitUntil(caches.keys().then(keys=>
 Promise.all(keys.filter(k=>k.startsWith('catanBot-pwa-')&&k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',event=>{
 const r=event.request; if(r.method!=='GET') return;
 const u=new URL(r.url), internal=u.origin===self.location.origin&&u.href.startsWith(self.registration.scope);
 if(!internal) return;
 if(r.mode==='navigate'){
   event.respondWith(fetch(r).catch(()=>caches.match(new URL('./index.html',self.registration.scope).href)));
   return;
 }
 event.respondWith(caches.match(r).then(saved=>saved||fetch(r).then(async response=>{
   if(response.ok) await caches.open(CACHE).then(c=>c.put(r,response.clone())).catch(()=>{});
   return response;
 })));
});
