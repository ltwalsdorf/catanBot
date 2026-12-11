const RESOURCES = ['wood','brick','sheep','wheat','ore'];
const RESOURCE = {
  wood:['Lumber','🪵','#27674d'], lumber:['Lumber','🪵','#27674d'], forest:['Lumber','🪵','#27674d'],
  brick:['Brick','🧱','#a94b35'], hills:['Brick','🧱','#a94b35'],
  sheep:['Wool','🐑','#639957'], wool:['Wool','🐑','#639957'], pasture:['Wool','🐑','#639957'],
  wheat:['Grain','🌾','#b17a2e'], grain:['Grain','🌾','#b17a2e'], fields:['Grain','🌾','#b17a2e'],
  ore:['Ore','⛰','#54667b'], mountains:['Ore','⛰','#54667b'],
  desert:['Desert','✧','#9b7d58'], generic:['Any','✦','#61777c'],
};
const SEAT_COLORS = ['#48d8e8','#ff886b','#f6ce62','#bba9ff'];
const BUILDS = {road:['Road','1 lumber · 1 brick'],settlement:['Settlement','1 lumber · 1 brick · 1 wool · 1 grain'],city:['City','2 grain · 3 ore'],dev:['Development card','1 wool · 1 grain · 1 ore']};
const h = (s) => String(s ?? '').replace(/[&<>"']/g,c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = (n,d=0) => Number.isFinite(Number(n)) ? Number(n) : d;
const idOf = (v) => String(v !== null && typeof v === 'object' ? (v.id ?? v.index ?? '') : v ?? '');
const resourceKey = (v) => v == null || v === '' ? 'desert' : (RESOURCES[num(v,-1)] ?? idOf(v).toLowerCase()) || 'desert';
const resource = (n) => RESOURCE[resourceKey(n)] ?? RESOURCE.generic;
const seatColor = (n) => SEAT_COLORS[num(n,-1)] ?? '#96a9aa';
const coords = (a) => [num(a?.x),num(a?.y)];
const dist = (a,b) => Math.hypot(num(a.x)-num(b.x),num(a.y)-num(b.y));
const owned = (x) => x !== undefined && x !== null && num(x,-1) >= 0;
const humanCount = (hand,key,index) => num(Array.isArray(hand) ? hand[index] : (hand?.[key] ?? hand?.[resource(key)[0].toLowerCase()]));
const keyOf = (kind) => idOf(kind).toLowerCase().replaceAll('-','_');
const subject = (kind) => {
  const k = keyOf(kind);
  if (['road','build_road','place_road','free_road'].includes(k)) return 'road';
  if (k.includes('settlement') || k === 'settle') return 'settlement';
  if (k.includes('city')) return 'city';
  if (k.includes('robber') && !k.includes('steal')) return 'robber';
  return null;
};
const formKind = (kind) => {
  const k = keyOf(kind);
  if (k === 'offer' || k === 'counter') return k;
  if (k === 'discard') return k;
  return null;
};
const diceText = (dice) => Array.isArray(dice) ? dice.join(' + ')+' = '+dice.reduce((a,b)=>a+num(b),0) : (dice?.total ?? dice?.sum ?? dice ?? '–');
const randomSeed = () => globalThis.crypto?.getRandomValues ? crypto.getRandomValues(new Uint32Array(1))[0] : Math.floor(Math.random()*2**32);
const HOT = new Set([6,8]);

export function mountPlay(container, engine) {
  if (!container || !engine) throw new TypeError('Play requires a container and a game engine.');
  container.classList.add('cb-play');
  container.innerHTML = '<div class="cb-play-inner"><div data-cb="screen"></div><div class="cb-sr" role="status" aria-live="polite" data-cb="announce"></div></div>';
  const screen = container.querySelector('[data-cb=screen]');
  const announce = container.querySelector('[data-cb=announce]');
  let mode='setup', game=null, options=[], selections=[], pending=false, loaded=false, error='', pick='', editor=null, victimTile=null, legal=[], saved=null, alive=true;

  function say(s) { announce.textContent = s; }
  function report(e) { error = e instanceof Error ? e.message : String(e); say(error); }
  const labelOf = (seat) => game?.players?.[seat]?.name ?? (seat===0?'You':'Bot '+seat);

  function renderSetup() {
    const available = options.filter(x=>x.available!==false && x.id != null);
    const groups=[...new Set(options.map(x=>x.group||'Baselines'))];
    const descriptions = selections.map(id=>options.find(x=>idOf(x.id)===id)?.description || '');
    const canStart=loaded && available.length && selections.length===3 && selections.every(s=>available.some(x=>idOf(x.id)===s)) && !pending;
    screen.innerHTML =
      '<section class="cb-lobby"><div class="cb-lobby-copy"><p class="cb-kicker">Play lab · Four players</p><h1>Take a seat at the board.</h1>'+
      '<p>Play a fresh board against three opponents of your choice. Try different lineups to see where each bot excels or struggles.</p>'+
      '<ul class="cb-perks"><li>Randomized base-game map</li><li>One human · three bots</li><li>First to 10 victory points</li></ul></div>'+
      '<form class="cb-lobby-form" data-cb="lobby"><h2>Your opponents</h2><p>Choose a policy for each seat. You can repeat the same bot.</p>'+
      [0,1,2].map(i=>'<div class="cb-seatchoice"><span class="cb-seatmark" style="--seat:'+seatColor(i+1)+'" aria-hidden="true">'+(i+2)+'</span><div><label for="cb-seat-'+i+'">Opponent '+(i+1)+'</label><select id="cb-seat-'+i+'" name="opponent'+i+'" data-seat="'+i+'" '+(!loaded||pending?'disabled':'')+'>'+
        (options.length ? groups.map(group=>'<optgroup label="'+h(group)+'">'+ options.filter(x=>(x.group||'Baselines')===group).map(x=>'<option value="'+h(x.id)+'" '+(selections[i]===idOf(x.id)?'selected ':'')+(x.available===false?'disabled ':'')+'>'+h(x.name)+(x.available===false?' (unavailable)':'')+'</option>').join('')+'</optgroup>').join('') : '<option>'+ (loaded?'No opponents available':'Loading opponents…')+'</option>')+
        '</select><small data-cb-desc="'+i+'">'+h(descriptions[i])+'</small></div></div>').join('')+
      '<div class="cb-lobby-actions"><button class="cb-primary" type="submit" '+(canStart?'':'disabled')+'>'+(pending?'Dealing board…':'Start a new game')+'</button>'+
        (saved?'<button type="button" data-cb-cmd="return">Return to game</button>':'')+
        (loaded&&!options.length?'<button type="button" data-cb-cmd="retry">Retry loading opponents</button>':'')+'</div>'+
      (error?'<p class="cb-error" role="alert">'+h(error)+'</p>':'')+
      '<small class="cb-muted">Expect the first game to take a moment while the engine loads.</small></form></section>';
  }

  function matchTarget(x,type) {
    if (x.target != null) return idOf(x.target);
    return idOf(x.vertex ?? x.edge ?? x.tile ?? x.location ?? '');
  }

  function boardSvg(board) {
    const tiles=board?.tiles??[], vertices=board?.vertices??[], edges=board?.edges??[], ports=board?.ports??[];
    if (!tiles.length || !vertices.length) return '<p class="cb-muted">Waiting for the board…</p>';
    const byId=new Map(vertices.map((v,i)=>[idOf(v.id??i),v]));
    const [minX,maxX,minY,maxY] = [Math.min(...vertices.map(v=>num(v.x))),Math.max(...vertices.map(v=>num(v.x))),Math.min(...vertices.map(v=>num(v.y))),Math.max(...vertices.map(v=>num(v.y)))];
    const samples=edges.map(e=>[byId.get(idOf(e.a)),byId.get(idOf(e.b))]).filter(([a,b])=>a&&b).map(([a,b])=>dist(a,b)).filter(x=>x>0).sort((a,b)=>a-b);
    const unit=samples[Math.floor(samples.length/2)] || dist(tiles[0], [...vertices].sort((a,b)=>dist(tiles[0],a)-dist(tiles[0],b))[0]??tiles[0]) || 1;
    const pad=unit*1.15, X=minX-pad,Y=minY-pad,W=Math.max(unit,maxX-minX)+2*pad,H=Math.max(unit,maxY-minY)+2*pad;
    const point=(v)=>coords(v).join(',');
    const active=(type,tid)=>!pending && legal.find(a=>subject(a.kind)===type&&matchTarget(a,type)===tid);
    function actionAttrs(a) {
      return ' data-action="'+h(a.id)+'" aria-label="'+h(a.label)+'" tabindex="0" role="button"';
    }
    const tileShapes=tiles.map((t,i)=>{
      const [x,y]=coords(t);const key=resourceKey(t.resource),[name,icon,color]=resource(t.resource);
      const corners=(t.vertices??[]).map(v=>byId.get(idOf(v))).filter(Boolean);
      const poly=(corners.length===6?corners:[...vertices].sort((a,b)=>dist(t,a)-dist(t,b)).slice(0,6)).sort((a,b)=>Math.atan2(num(a.y)-y,num(a.x)-x)-Math.atan2(num(b.y)-y,num(b.x)-x));
      const a=active('robber',idOf(t.id??i));
      const token=t.number!=null && num(t.number)>0;
      const dots=token ? Math.max(1, 6-Math.abs(7-num(t.number))) : 0;
      const robber=t.robber===true || (board.robber!=null && idOf(board.robber)===idOf(t.id??i));
      return '<g class="cb-tile'+(a?' cb-legal':'')+'"'+(a?actionAttrs(a):'')+'><title>'+h(name)+(token?' · '+h(t.number):'')+(robber?' · Robber':'')+'</title>'+
        '<polygon class="cb-tile-inset" points="'+poly.map(point).join(' ')+'" fill="'+color+'" stroke="#214b4d" stroke-width="'+unit*.045+'" />'+
        '<text x="'+x+'" y="'+(y-(token?unit*.32:0))+'" font-size="'+unit*.36+'" class="cb-tile-icon">'+icon+'</text>'+
        (token?'<circle cx="'+x+'" cy="'+(y+unit*.15)+'" r="'+unit*.30+'" fill="#f5ead3" stroke="#ead6b3" stroke-width="'+unit*.028+'"/>'+
        '<text x="'+x+'" y="'+(y+unit*.13)+'" class="cb-token '+(HOT.has(num(t.number))?'cb-hot':'')+'" font-size="'+unit*.285+'">'+h(t.number)+'</text>'+
        '<text x="'+x+'" y="'+(y+unit*.32)+'" class="cb-token '+(HOT.has(num(t.number))?'cb-hot':'')+'" font-size="'+unit*.085+'">'+('•'.repeat(dots))+'</text>':'')+
        (robber?'<g class="cb-robber" transform="translate('+(x+unit*.36)+' '+(y-unit*.13)+') scale('+unit+')"><circle cy="-.09" r=".11"/><path d="M-.14 .20 Q-.11 -.03 0 -.03 Q.11 -.03 .14 .20 Z"/></g>':'')+
        '</g>';
    }).join('');
    const portsShapes=ports.map(p=>{
      const a=byId.get(idOf(p.a??p.vertices?.[0])),b=byId.get(idOf(p.b??p.vertices?.[1]));
      if (!a||!b) return '';
      const nx=(num(a.x)+num(b.x))/2,ny=(num(a.y)+num(b.y))/2;
      const dx=nx-(minX+maxX)/2,dy=ny-(minY+maxY)/2,l=Math.hypot(dx,dy)||1;
      const x=nx+dx/l*unit*.57,y=ny+dy/l*unit*.57;
      return '<g class="cb-port"><path d="M'+point(a)+' L'+x+','+y+' L'+point(b)+'" fill="none" stroke="#8bb3a9" stroke-width="'+unit*.035+'"/><rect x="'+(x-unit*.31)+'" y="'+(y-unit*.17)+'" rx="'+unit*.1+'" width="'+unit*.62+'" height="'+unit*.34+'"/><text x="'+x+'" y="'+y+'" font-size="'+unit*.17+'">'+h(p.ratio??(p.resource==null?3:2))+':1 '+resource(p.resource??'generic')[1]+'</text></g>';
    }).join('');
    const roadShapes=edges.map((e,i)=>{
      const a=byId.get(idOf(e.a)),b=byId.get(idOf(e.b)); if(!a||!b)return '';
      const choice=active('road',idOf(e.id??i)), legalRoad=choice && (!pick||pick==='road');
      if(!owned(e.owner) && !legalRoad) return '';
      const [x1,y1]=coords(a),[x2,y2]=coords(b);
      const L=(width,stroke,cl='')=>'<line x1="'+x1+'" x2="'+x2+'" y1="'+y1+'" y2="'+y2+'" stroke-width="'+unit*width+'" stroke="'+stroke+'" stroke-linecap="round" class="'+cl+'"/>';
      return '<g class="'+(legalRoad?'cb-road-target':'cb-road')+'"'+(legalRoad?actionAttrs(choice):'')+'>'+
      (legalRoad?L(.46,'transparent','cb-hit')+L(.075,'#d2fcf1','cb-road-highlight'):L(.19,'#1d3433')+L(.125,seatColor(e.owner)))+'</g>';
    }).join('');
    const buildings=vertices.map((v,i)=>{
      const [x,y]=coords(v), settlement=active('settlement',idOf(v.id??i)),city=active('city',idOf(v.id??i)),
       choice=(pick==='city'?city:pick==='settlement'?settlement:pick?null:city??settlement);
      if(!choice&&!owned(v.owner))return '';
      const kind=keyOf(v.kind), color=seatColor(v.owner);
      const house=kind==='city'? 'M-.13 .09V-.17H.01V-.24L.23 -.08V.16H-.13Z M-.27 .16V-.05L-.14 -.15L-.015 -.05V.16Z':'M-.17 .13V-.04L0 -.20L.17 -.04V.13Z';
      return '<g class="'+(choice?'cb-vertex-target':'cb-building')+'"'+(choice?actionAttrs(choice):'')+' transform="translate('+x+' '+y+') scale('+unit+')">'+
        (choice?'<circle class="cb-hit" r=".34" fill="transparent"/><circle class="cb-vertex-highlight" r=".13" fill="#e2ffed" stroke="#2a4946" stroke-width=".033"/>':'')+
        (owned(v.owner)?'<path d="'+house+'" fill="'+color+'" stroke="#1f3233" stroke-width=".04" stroke-linejoin="round"/>':'')+'</g>';
    }).join('');
    return '<svg class="cb-board-svg" viewBox="'+[X,Y,W,H].join(' ')+'" role="group" aria-label="Interactive Catan island board" style="--unit:'+unit+'"><defs><pattern id="cb-water" width="'+unit*.85+'" height="'+unit*.65+'" patternUnits="userSpaceOnUse"><path d="M0 '+unit*.36+' q'+unit*.09+' -'+unit*.06+' '+unit*.18+' 0 t'+unit*.18+' 0" stroke="#284d51" stroke-width="'+unit*.025+'" fill="none"/></pattern></defs><rect x="'+X+'" y="'+Y+'" width="'+W+'" height="'+H+'" rx="'+unit*.3+'" fill="url(#cb-water)"/>'+portsShapes+tileShapes+roadShapes+buildings+'</svg>';
  }

  function actionGroups() {
    let map=new Map();
    for (const a of legal) {
      const k=subject(a.kind);
      if (k && a.target!=null) {
        if (pick===k && k!==null) {
          const next=map.get(k)??[]; next.push(a); map.set(k,next);
        } else if (!map.has(k)) map.set(k,[]);
      }
    }
    const grouped=[...map].map(([k,actions])=>
      '<div class="cb-action-group"><button class="cb-action" type="button" data-pick="'+k+'" aria-pressed="'+(pick===k)+'" '+(pending?'disabled':'')+'>'+h(BUILDS[k]?.[0]??'Move robber')+'</button>'+
        (actions.length ? '<details class="cb-target-list"><summary>Choose a target from a list</summary><ul>'+ actions.map(a=>'<li><button type="button" data-action="'+h(a.id)+'" '+(pending?'disabled':'')+'>'+h(a.label)+' '+h(a.target!=null?'#'+(num(a.target)+1):'')+(a.detail?' · '+h(a.detail):'')+'</button></li>').join('')+'</ul></details>' : '')+'</div>').join('');
    const individual=legal.filter(a=>!subject(a.kind)||a.target==null);
    const trades=individual.filter(a => /trade|maritime|bank/i.test(keyOf(a.kind)) && !formKind(a.kind) && keyOf(a.kind)!=='trade_response');
    const tradeIds = new Set(trades.map(x=>idOf(x.id)));
    return '<div class="cb-action-grid">'+grouped+
      individual.filter(a=>!tradeIds.has(idOf(a.id))).map(a=>'<button type="button" data-action="'+h(a.id)+'" class="cb-action '+(/^(end|pass|roll)/i.test(keyOf(a.kind)) ? 'cb-mainaction':'')+'" '+(pending?'disabled':'')+' aria-label="'+h(a.label)+'">'+h(a.label)+(a.detail?'<small>'+h(a.detail)+'</small>':'')+'</button>').join('')+
      '</div>'+
      (trades.length?'<details class="cb-target-list"><summary>Bank and port trades ('+trades.length+')</summary><ul>'+trades.map(a=>'<li><button type="button" data-action="'+h(a.id)+'" '+(pending?'disabled':'')+'>'+h(a.detail??a.label)+'</button></li>').join('')+'</ul></details>':'')+
      (pick?'<p class="cb-target-hint">Select a highlighted '+({road:'edge',settlement:'intersection',city:'settlement',robber:'hex'}[pick]??'target')+' on the board.</p>':'');
  }

  function renderEditor() {
    if(!editor)return '';
    const cfg=formKind(editor.kind), isDiscard=cfg==='discard', hand=game?.players?.[0]?.resources;
    const need=editor.required ?? editor.count ?? game?.discardCount ?? Math.floor(RESOURCES.reduce((sum,k,i)=>sum+humanCount(hand,k,i),0)/2);
    const row=(prefix,limit)=>'<div class="cb-trade-inputs">'+RESOURCES.map((key,i)=>{
      const [name,icon]=resource(key),count=humanCount(hand,key,i);
      return '<div><label for="cb-'+prefix+i+'"><span aria-hidden="true">'+icon+'</span><span>'+name+'</span></label><input id="cb-'+prefix+i+'" type="number" inputmode="numeric" min="0" max="'+(limit? count:19)+'" name="'+prefix+i+'" value="0" required></div>';
    }).join('')+'</div>';
    return '<form class="cb-action-editor" data-cb="editor" aria-label="'+h(editor.label)+'"><h3>'+h(editor.label)+'</h3>'+
    (isDiscard?'<p>Choose exactly '+h(need)+' resource card'+(need===1?'':'s')+' to discard.</p>'+row('give',true):'<label for="cb-target-seat">Send to</label><select id="cb-target-seat" name="target">'+
      (cfg==='offer'?'<option value="">All opponents</option>':'')+[1,2,3].filter(i=>cfg==='counter'?i===num(editor.target??game.offer?.maker,-1):i!==num(editor.target,-1)||editor.target==null).map(i=>'<option value="'+i+'">'+h(labelOf(i))+'</option>').join('')+'</select><h4>You give</h4>'+row('give',true)+'<h4>You receive</h4>'+row('take',false))+
      '<p class="cb-error" data-cb="formError" hidden></p><div class="cb-editor-buttons"><button class="cb-primary" type="submit">'+(isDiscard?'Discard cards':'Send trade')+'</button><button type="button" data-cb-cmd="close-editor">Cancel</button></div></form>';
  }

  function renderVictim() {
    const choices=legal.filter(a=>subject(a.kind)==='robber'&&matchTarget(a,'robber')===victimTile);
    return '<section class="cb-action-editor" aria-label="Choose a robber target"><h3>Choose a player to steal from</h3><div class="cb-action-grid">'+choices.map(a=>'<button type="button" data-victim="'+h(a.id)+'">'+h(a.detail??a.label)+'</button>').join('')+'</div><button type="button" data-cb-cmd="close-editor">Choose another tile</button></section>';
  }
  function renderOffer() {
    const o=game.offer;
    if(!o)return '';
    const describe=(counts)=>RESOURCES.map((key,i)=>{const n=humanCount(counts,key,i);return n?n+' '+resource(key)[0].toLowerCase():'';}).filter(Boolean).join(', ') || 'nothing';
    return '<div class="cb-live-offer"><strong>'+h(labelOf(o.maker))+' offers a trade'+(o.accepted?' · accepted':'')+'</strong><p>'+h(labelOf(o.maker))+' gives '+h(describe(o.give))+' and asks for '+h(describe(o.take))+'.</p></div>';
  }
  function gameBanner() {
    if (game.winner!=null && game.winner!==false && num(game.winner,-1)>=0) return num(game.winner,-1)===0?'You won!':labelOf(num(game.winner))+' wins';
    if (game.finished || keyOf(game.phase)==='finished' || keyOf(game.phase)==='game_over') return 'Game over';
    if (pending) return 'Resolving the turn…';
    if (legal.length || num(game.activePlayer,-1)===0) return 'Your move';
    return labelOf(game.activePlayer)+' is playing';
  }

  function renderGame() {
    if (!game) return;
    legal = Array.isArray(game.actions) ? game.actions.filter(a=>a&&a.id!=null) : [];
    if (pick && !legal.some(a=>subject(a.kind)===pick)) pick='';
    const status=gameBanner(), hand=game.players?.[0]?.resources;
    const combinedStatus = legal.length&&game.hint&&!pending ? game.hint : (
      pending?'The simulator is processing actions.':
      (keyOf(game.phase).includes('setup')?'Place your starting settlement and road.':
      (legal.length?'Choose an action below or tap a highlighted spot.':'The game is settled when a player reaches ten points.')));
    const playerCards=(game.players??[]).map((p,i)=>{
      const details=[p.roads!=null&&h(p.roads)+' roads',p.knights!=null&&h(p.knights)+' knights'].filter(Boolean);
      const handSize=num(p.handSize??p.resourceCount??(typeof p.resources==='number'?p.resources: (Array.isArray(p.resources)?p.resources.reduce((s,b)=>s+num(b),0):0)));
      return '<article class="cb-player '+(num(game.activePlayer,-1)===i?'cb-player-current':'')+'" style="--seat:'+seatColor(i)+'"><div><span class="cb-player-name">'+h(p.name??labelOf(i))+'</span><span class="cb-player-meta">'+(i===0?'Human':h(p.policy??p.botId?.replaceAll('-',' ')??'Bot'))+'</span></div><strong title="Victory points">'+h(p.vp??p.points??0)+' <small>VP</small></strong><span class="cb-player-stats">'+handSize+' resources'+((p.devCount!=null||p.devCards!=null)?' · '+h(p.devCount??(Array.isArray(p.devCards)?p.devCards.length:p.devCards))+' dev':'')+(details.length?' · '+details.join(' · '):'')+(p.longestRoad?' · Longest Road':'')+(p.largestArmy?' · Largest Army':'')+'</span></article>';
    }).join('');
    const history=(game.history??[]).slice(-100).reverse().map(e=>'<li><span style="--seat:'+seatColor(e?.seat)+'" class="cb-logdot"></span><span>'+h(typeof e==='string'?e:e.text??e.message)+'</span></li>').join('');
    screen.innerHTML = '<section class="cb-game"><header class="cb-game-head"><div><p class="cb-kicker">Play lab · Table '+h(game.seed??'—')+'</p><h1>Catan table</h1></div><div class="cb-game-top-buttons"><button type="button" data-cb-cmd="setup" '+(pending?'disabled':'')+'>Change lineup</button></div></header>'+
      '<div class="cb-players" aria-label="Players">'+playerCards+'</div>'+
      '<div class="cb-game-layout"><section class="cb-board-card" aria-label="Game board"><div class="cb-board-head"><div><strong>'+h(status)+'</strong><p>'+h(combinedStatus)+'</p></div><div class="cb-dice" aria-label="Last dice roll"><span aria-hidden="true">⚄</span> '+h(diceText(game.dice))+'</div></div>'+
      boardSvg(game.board)+'<div class="cb-board-foot"><span>Turn '+h(game.turn??'—')+'</span><span>'+h(keyOf(game.phase).replaceAll('_',' '))+'</span><span>Board '+h(game.seed??'—')+'</span></div></section>'+
      '<aside class="cb-side"><section class="cb-panel"><h2>Your resources</h2><div class="cb-hand">'+
      RESOURCES.map((key,i)=>{const [name,icon,color]=resource(key),count=humanCount(hand,key,i);return '<div title="'+h(name)+'" style="--resource:'+color+'"><span aria-hidden="true">'+icon+'</span><strong>'+count+'</strong><small>'+h(name)+'</small></div>';}).join('')+'</div>'+
      (Array.isArray(game.players?.[0]?.devCards)&&game.players[0].devCards.length?'<p class="cb-muted cb-dev-hand">Development cards: '+h(game.players[0].devCards.join(', '))+'</p>':'')+
      '</section><section class="cb-panel cb-actions-panel"><h2>Actions</h2>'+
      renderOffer()+(error?'<p class="cb-error" role="alert">'+h(error)+'</p>':'')+
      (editor?renderEditor():victimTile!=null?renderVictim():legal.length?actionGroups():pending?'<p>Waiting for the simulator…</p>':'<p>No legal actions to take.</p>')+
      '</section></aside></div>'+
      '<details class="cb-panel cb-history" '+(history?'':'open')+'><summary>Game history <span>'+h((game.history??[]).length)+' events</span></summary><ol aria-label="Latest events first">'+(history||'<li>No events yet.</li>')+'</ol></details></section>';
    say(status);
  }

  async function catalog() {
    pending=true;loaded=false;error='';renderSetup();
    try {
      const result=await engine.catalog();
      if(!alive)return;
      options=Array.isArray(result)?result:(result?.opponents??result?.models??[]);
      const preferred=options.filter(x=>x.available!==false && x.id!=null);
      selections=[0,1,2].map((i)=>idOf(preferred[i%preferred.length]?.id));
    } catch(e) { if(alive){options=[];report(e);} }
    finally { if(alive){pending=false;loaded=true;if(mode==='setup')renderSetup();} }
  }

  async function start() {
    if (pending || !loaded || selections.some(x=>!x)) return;
    pending=true;error='';renderSetup();say('Dealing the board…');
    try {
      const snapshot=await engine.start({opponents:[...selections],seed:randomSeed()});
      if (!alive) return;
      if (!snapshot?.board) throw new Error('The simulator did not return a game board.');
      game=snapshot;saved=snapshot;mode='game';pick='';editor=null;victimTile=null;
    } catch(e) { if(alive)report(e); }
    finally{if(alive){pending=false;(mode==='setup'?renderSetup:renderGame)();}}
  }

  async function act(a, args, victimChosen=false) {
    if (pending || !a) return;
    if (!victimChosen && subject(a.kind)==='robber') {
      const target=matchTarget(a,'robber');
      const alternatives=legal.filter(c=>subject(c.kind)==='robber'&&matchTarget(c,'robber')===target);
      if (alternatives.length>1) {
        victimTile=target;renderGame();screen.querySelector('[data-victim]')?.focus();return;
      }
    }
    if (args===undefined && formKind(a.kind)) {
      editor=a;renderGame();screen.querySelector('[data-cb=editor] input')?.focus();return;
    }
    const actionHint=screen.querySelector('[data-action="'+CSS.escape(idOf(a.id))+'"]');
    const wasBoard=actionHint?.namespaceURI==='http://www.w3.org/2000/svg';
    error='';pending=true;editor=null;victimTile=null;pick='';renderGame();
    try { const next=await engine.act(args===undefined?a.id:{id:a.id,args}); if(alive&&next?.board){game=next;saved=next;}else if(alive)throw new Error('The simulator did not return a game state.'); }
    catch(e){if(alive)report(e);}
    finally{if(alive){pending=false;renderGame();if(wasBoard){const next=screen.querySelector('svg [data-action]');next?.focus({preventScroll:true});}}}
  }

  function cmd(name) {
    if(pending)return;
    if(name==='retry')catalog();
    if(name==='setup'){mode='setup';saved=game;error='';renderSetup();}
    if(name==='return'){mode='game';game=saved;error='';renderGame();}
    if(name==='close-editor'){editor=null;victimTile=null;renderGame();}
  }

  function click(e) {
    const trigger=e.target.closest('[data-action],[data-victim],[data-pick],[data-cb-cmd]');
    if(!trigger||!container.contains(trigger)||pending)return;
    if(trigger.dataset.cbCmd){cmd(trigger.dataset.cbCmd);return;}
    if(trigger.dataset.pick){
      const kind=trigger.dataset.pick;pick=pick===kind?'':kind;renderGame();
      if(pick&&globalThis.matchMedia?.('(max-width: 800px)').matches)screen.querySelector('.cb-board-card')?.scrollIntoView({block:'nearest'});
      screen.querySelector('[data-pick="'+kind+'"]')?.focus({preventScroll:true});return;
    }
    const a=legal.find(a=>idOf(a.id)===(trigger.dataset.action??trigger.dataset.victim));
    if(a) act(a,undefined,trigger.dataset.victim!=null);
  }
  function keyboard(e) {
    if(e.target.namespaceURI!=='http://www.w3.org/2000/svg' || !e.target.hasAttribute('data-action') || !['Enter',' '].includes(e.key))return;
    e.preventDefault();click(e);
  }
  function change(e) {
    if(e.target.dataset.seat!=null){
      const i=num(e.target.dataset.seat);
      selections[i]=e.target.value;
      const node=screen.querySelector('[data-cb-desc="'+i+'"]');
      if(node)node.textContent=options.find(x=>idOf(x.id)===selections[i])?.description??'';
    }
  }
  function submit(e) {
    const type=e.target.dataset.cb;
    if(!['lobby','editor'].includes(type))return;
    e.preventDefault();
    if(type==='lobby'){start();return;}
    if(!editor||pending)return;
    const form=new FormData(e.target);
    const cfg=formKind(editor.kind);
    const bins=(p)=>RESOURCES.map((_,i)=>num(form.get(p+i)));
    const give=bins('give'),take=bins('take');
    const sum=(x)=>x.reduce((s,n)=>s+n,0);
    const need=editor.required??editor.count??game.discardCount??Math.floor(RESOURCES.reduce((s,k,i)=>s+humanCount(game.players?.[0]?.resources,k,i),0)/2);
    const issue=cfg==='discard'&&sum(give)!==need ? 'Choose exactly '+need+' cards.' : cfg!=='discard'&&(!sum(give)||!sum(take)) ? 'Choose at least one card on both sides.' : cfg!=='discard'&&give.some((g,i)=>g&&take[i])?'You cannot give and receive the same resource.':'';
    if(issue){const n=e.target.querySelector('[data-cb=formError]');n.hidden=false;n.textContent=issue;say(issue);return;}
    const raw=form.get('target');
    act(editor,cfg==='discard'?give:[raw==null||raw===''?null:num(raw),give,take]);
  }

  container.addEventListener('click',click);container.addEventListener('keydown',keyboard);container.addEventListener('change',change);container.addEventListener('submit',submit);
  renderSetup();
  let started=false;
  return {activate(){if(!started){started=true;catalog();}},destroy(){alive=false;container.removeEventListener('click',click);container.removeEventListener('keydown',keyboard);container.removeEventListener('change',change);container.removeEventListener('submit',submit);container.replaceChildren();}};
}
