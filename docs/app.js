import {mountView} from './view.js';
import {mountPlay} from './play.js';
import {engine} from './engine.js';
import {QA_ORIGIN, attachQaBridge} from './qa-bridge.js';
const views = {
  view:[document.querySelector('#view-tab'),document.querySelector('#view-panel')],
  play:[document.querySelector('#play-tab'),document.querySelector('#play')],
  model:[document.querySelector('#model-tab'),document.querySelector('#model-panel')],
};
mountView(views.view[1]);
const qa = location.origin === QA_ORIGIN;
const playModule = mountPlay(views.play[1],engine,{qa});
if (qa) attachQaBridge(QA_ORIGIN,playModule.qa);
const routes = {view:'#/',play:'#/play',model:'#/model'};
const keys = Object.keys(routes);
const active = ()=>keys.find(key=>routes[key]===location.hash) ?? 'view';
function show(){
  const selected=active();
  for (const [key,[tab,panel]] of Object.entries(views)){
    const shown=selected===key;
    tab.setAttribute('aria-selected',String(shown)); tab.tabIndex=shown?0:-1;
    panel.hidden=!shown;
  }
  const playing=selected==='play';
  document.querySelector('meta[name=theme-color]').content=playing?'#131c2d':'#182b22';
  if (playing) playModule.activate(); else playModule.deactivate();
}
for (const [key,[tab]] of Object.entries(views)) {
  tab.addEventListener('click',()=>{location.hash=routes[key];});
  tab.addEventListener('keydown',e=>{
    if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key)) return;
    e.preventDefault();
    const index=keys.indexOf(key);
    const dest=e.key==='Home'?keys[0]:e.key==='End'?keys.at(-1):
      keys[(index+(e.key==='ArrowRight'?1:-1)+keys.length)%keys.length];
    views[dest][0].click(); views[dest][0].focus();
  });
}
window.addEventListener('hashchange',show); show();
if (!qa && 'serviceWorker' in navigator) navigator.serviceWorker.register('./sw.js').catch(console.warn);
let install;
const button=document.querySelector('#install');
window.addEventListener('beforeinstallprompt',e=>{e.preventDefault(); install=e; button.hidden=false;});
button.addEventListener('click',async()=>{if(install) await install.prompt(); install=null; button.hidden=true;});
window.addEventListener('appinstalled',()=>{button.hidden=true;});
