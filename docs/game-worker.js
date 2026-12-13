/* catanBot inference and simulation run off the UI thread. */
const runtimeFiles = ['board.py','simulator.py','run.py','resource_tracker.py','weighted_bot.py',
  'ppo_policy.py','ppo_beliefs.py','ppo_graph.py','ppo_opening.py','ppo_trade.py','ppo_road.py',
  'strategy_policy.py','planning_v2.py','planning_snake.py','planning_cards.py','planning_snake_cards.py','planning_counteroffer.py','planning_monopoly.py','planning_trade_premium.py','planning_trade_defense.py','planning_certified_finish.py','planning_extended_finish.py','planning_commit_finish.py','planning_winning_offer.py','browser_tensor.py','browser_checkpoint.py','browser_game.py'];
const pyodideURL = new URL('./vendor/pyodide/',self.location.href).href;
const qa = self.location.origin === 'http://127.0.0.1:8765';
let init, numpy;
async function fetchBytes(path) {
  const r=await fetch(new URL(path,self.location.href));
  if (!r.ok) throw new Error('Could not load '+path+' ('+r.status+').');
  return r.arrayBuffer();
}
async function catalog() {
  const r = await fetch(new URL('./bots.json',self.location.href));
  if (!r.ok) throw new Error('Could not load opponent list.');
  return r.json();
}
async function boot() {
  if (!init) init=(async()=>{
    importScripts(pyodideURL+'pyodide.js');
    const [py,files]=await Promise.all([loadPyodide({indexURL:pyodideURL}),
      Promise.all(runtimeFiles.map(async name=>[name,await fetchBytes('./runtime/'+name)]))]);
    py.FS.mkdir('/game'); py.FS.mkdir('/models');
    for (const [n,bytes] of files) py.FS.writeFile('/game/'+n,new Uint8Array(bytes));
    py.runPython("import sys; sys.path.insert(0,'/game'); from browser_game import run_request");
    return py;
  })().catch(e=>{init=null;throw e;});
  return init;
}
const modelCache=new Map();
async function modelPath(py, bot) {
  if (!modelCache.has(bot.id)) {
    modelCache.set(bot.id,(async()=>{
      const path='/models/'+encodeURIComponent(bot.id)+(bot.path.endsWith('.json')?'.json':'.npz');
      const bytes=await fetchBytes(bot.path);
      py.FS.writeFile(path,new Uint8Array(bytes)); return path;
    })().catch(e=>{modelCache.delete(bot.id);throw e;}));
  }
  return modelCache.get(bot.id);
}
function invoke(py, payload) {
  const request = JSON.stringify(payload);
  py.globals.set('request_js',request);
  return JSON.parse(py.runPython('run_request(request_js)'));
}
async function evaluate(e) {
  if (e.op==='catalog') {
    const opponents=await catalog();
    let rankings=null;
    try {
      const r=await fetch(new URL('./opponent-ranks.json',self.location.href));
      if(r.ok)rankings=await r.json();
    } catch { /* The game is playable without ranking data. */ }
    return {opponents:opponents.map(bot=>({...bot,ranking:rankings?.models?.[bot.id]??null})),
            rankingPanel:rankings?.panel??null};
  }
  const py = await boot();
  if (e.op==='start') {
    if (!Array.isArray(e.opponents)||e.opponents.length!==3||!Number.isInteger(e.seed)) throw new Error('Choose three bots and a board seed.');
    const index=new Map((await catalog()).map(bot=>[bot.id,bot]));
    const bots=e.opponents.map(id=>index.get(id));
    if (bots.some(bot=>!bot||bot.available===false)) throw new Error('One of these bots is unavailable.');
    const files=bots.filter(b=>b.path);
    const needsNumpy=files.some(bot=>!bot.path.endsWith('.json'));
    if (needsNumpy && !numpy) numpy=py.loadPackage('numpy').catch(e=>{numpy=null;throw e;});
    const modelPaths=Object.fromEntries(await Promise.all(files.map(async bot=>[bot.id,await modelPath(py,bot)])));
    if (needsNumpy) await numpy;
    const humanSeat=e.humanSeat??0;
    if(!Number.isInteger(humanSeat)||humanSeat<0||humanSeat>3)throw new Error('Invalid human seat.');
    const opponentSeats=[0,1,2,3].filter(s=>s!==humanSeat);
    const names=bots.map((b,i)=>bots.filter(x=>x.name===b.name).length>1?b.name+' · Seat '+(opponentSeats[i]+1):b.name);
    return invoke(py,{op:'start',seed:e.seed>>>0,opponents:e.opponents,names,modelPaths,humanSeat,qa});
  }
  if (e.op==='act') return invoke(py,{op:'act',id:e.action,args:e.args??null});
  if (e.op==='advance') return invoke(py,{op:'advance',skip:e.skip===true});
  if (e.op==='qa-choose' && qa) {
    const model = {id:'graph-imitation', path:'./models/graph-imitation.npz'};
    if (!numpy) numpy=py.loadPackage('numpy').catch(e=>{numpy=null;throw e;});
    const [, path] = await Promise.all([numpy, modelPath(py,model)]);
    return invoke(py,{op:e.op,revision:e.revision,modelPath:path});
  }
  throw new Error('Unknown game request.');
}
let queue=Promise.resolve();
self.onmessage=({data})=>{
  queue=queue.then(async()=>{
    try { self.postMessage({id:data.id,value:await evaluate(data)}); }
    catch(e){
      const lines=String(e.message||e).trim().split('\n').filter(Boolean);
      self.postMessage({id:data.id,error:lines[lines.length-1].replace(/^(ValueError|RuntimeError): /,'')});
    }
  });
};
