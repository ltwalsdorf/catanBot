import {QA_ORIGIN} from './qa-bridge.js';

const wait = new Map();
let seq=0, launch;
async function createWorker() {
  // A worker opened before SW control won't cache runtime or weight fetches.
  if (location.origin !== QA_ORIGIN && 'serviceWorker' in navigator && !navigator.serviceWorker.controller) {
    await Promise.race([
      new Promise(resolve=>navigator.serviceWorker.addEventListener('controllerchange',resolve,{once:true})),
      new Promise(resolve=>setTimeout(resolve,1800)),
    ]);
  }
  const worker=new Worker(new URL('./game-worker.js',import.meta.url));
  worker.onmessage=({data})=>{
    const p=wait.get(data.id);if(!p)return;
    wait.delete(data.id);
    data.error?p.reject(new Error(data.error)):p.resolve(data.value);
  };
  worker.onerror=()=>{
    for(const p of wait.values())p.reject(new Error('The game worker stopped. Try starting a new game.'));
    wait.clear();worker.terminate();launch=null;
  };
  return worker;
}
async function call(op,args={}) {
  if (!launch) launch=createWorker().catch(e=>{launch=null;throw e;});
  const worker=await launch;
  return new Promise((resolve,reject)=>{
    const id=++seq;wait.set(id,{resolve,reject});worker.postMessage({id,op,...args});
  });
}
export const engine={
  catalog:()=>call('catalog'),
  start:setup=>call('start',setup),
  advance:(options={})=>call('advance',options),
  act:action=>typeof action==='string'?call('act',{action}):call('act',{action:action.id,args:action.args}),
  qaChoose:revision=>call('qa-choose',{revision}),
};
