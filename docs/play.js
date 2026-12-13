import {resourceCard, developmentCard, tableIcon, seatStyle, seatColor} from './table-look.js';

const RESOURCES = ['wood','brick','sheep','wheat','ore'];
const RESOURCE = {
  wood:['Lumber','🪵','#27674d'], lumber:['Lumber','🪵','#27674d'], forest:['Lumber','🪵','#27674d'],
  brick:['Brick','🧱','#a94b35'], hills:['Brick','🧱','#a94b35'],
  sheep:['Wool','🐑','#639957'], wool:['Wool','🐑','#639957'], pasture:['Wool','🐑','#639957'],
  wheat:['Grain','🌾','#b17a2e'], grain:['Grain','🌾','#b17a2e'], fields:['Grain','🌾','#b17a2e'],
  ore:['Ore','⛰','#54667b'], mountains:['Ore','⛰','#54667b'],
  desert:['Desert','✧','#9b7d58'], generic:['Any','✦','#61777c'],
};

const BUILDS = {road:['Road','1 lumber · 1 brick'],settlement:['Settlement','1 lumber · 1 brick · 1 wool · 1 grain'],city:['City','2 grain · 3 ore'],dev:['Development card','1 wool · 1 grain · 1 ore']};
const h = (s) => String(s ?? '').replace(/[&<>"']/g,c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num = (n,d=0) => Number.isFinite(Number(n)) ? Number(n) : d;
const idOf = (v) => String(v !== null && typeof v === 'object' ? (v.id ?? v.index ?? '') : v ?? '');
const resourceKey = (v) => v == null || v === '' ? 'desert' : (RESOURCES[num(v,-1)] ?? idOf(v).toLowerCase()) || 'desert';
const resource = (n) => RESOURCE[resourceKey(n)] ?? RESOURCE.generic;
const present=(v)=>v!==null&&v!==undefined;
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
const emptyBundle=()=>RESOURCES.map(()=>0);
const totalCards=cards=>cards.reduce((sum,n)=>sum+n,0);

export function mountPlay(container, engine, {qa = false} = {}) {
  if (!container || !engine) throw new TypeError('Play requires a container and a game engine.');
  container.classList.add('cb-play');
  container.innerHTML = '<div class="cb-play-inner"><div data-cb="screen"></div><div class="cb-sr" role="status" aria-live="polite" data-cb="announce"></div></div>';
  const screen = container.querySelector('[data-cb=screen]');
  const announce = container.querySelector('[data-cb=announce]');
  let mode='setup', game=null, options=[], rankingPanel=null, selections=[], pending=false, loaded=false, error='', pick='', editor=null, trade=null, victimTile=null, confirmation=null, cardMenu=null, legal=[], saved=null, alive=true;
  let tableVisible=false, botBusy=false, paused=false, beatTimer=null, boardAnchor=null, boardRatio=1.13, historyOpen=false;
  let qaMatchId;
  const human=()=>game?.humanSeat??0;
  const humanPlayer=()=>game?.players?.[human()];
  const others=()=>[0,1,2,3].filter(seat=>seat!==human());
  const botTurn=()=>typeof engine.advance==='function'&&present(game?.actor)&&game.actor!==human()&&!present(game.winner);
  const waiting=()=>pending||botTurn();
  const overlayOpen=()=>!!(confirmation||editor||cardMenu||victimTile!==null);

  function say(s) { announce.textContent = s; }
  function report(e) { error = e instanceof Error ? e.message : String(e); say(error); }
  const labelOf = (seat) => game?.players?.[seat]?.name ?? (seat===human()?'You':'Bot '+seat);
  const nameHtml = (seat,label=labelOf(seat)) => '<span class="cb-colored-name" style="'+seatStyle(seat)+'">'+h(label)+'</span>';
  function coloredLog(text) {
    text=String(text??'');
    const names=(game?.players??[]).map((p,i)=>[p.name,i]).filter(x=>x[0]).sort((a,b)=>b[0].length-a[0].length);
    let cursor=0,html='';
    const escaped = n => Array.from(n,c => ('^$.*+?()[]{}|'+String.fromCharCode(92)).includes(c) ? String.fromCharCode(92)+c : c).join('');
    for (const match of String(text??'').matchAll(new RegExp(names.map(([n])=>escaped(n)).join('|')||'(?!)','g'))) {
      const at=match.index, end=at+match[0].length;
      if(/\w/.test(text[at-1]??'')||/\w/.test(text[end]??''))continue;
      html+=h(text.slice(cursor,at))+nameHtml(names.find(([n])=>n===match[0])[1],match[0]); cursor=end;
    }
    return html+h(String(text??'').slice(cursor));
  }
  function clearOverlay(){confirmation=null;editor=null;victimTile=null;cardMenu=null;boardAnchor=null;}
  function clearChoice(){clearOverlay();trade=null;}
  const scheduleBeat=()=>{
    clearTimeout(beatTimer);
    if(!alive||!tableVisible||mode!=='game'||paused||botBusy||!botTurn()||error)return;
    const fast=['end','reject','confirm','skip'].includes(game.lastMove?.kind);
    beatTimer=setTimeout(()=>advanceBots(qa),qa?75:fast?295:520);
  };
  async function advanceBots(skip) {
    if(!botTurn()||botBusy||pending)return;
    clearTimeout(beatTimer);
    botBusy=true; error='';
    try{
      const next=await engine.advance({skip});
      if(!alive)return;
      if(!next?.board)throw new Error('The simulator did not return a game state.');
      game=next;saved=next;
    }catch(e){if(alive){paused=true;report(e);}}
    finally{botBusy=false;if(alive&&mode==='game'){renderGame();scheduleBeat();}}
  }

  const percent = x=>new Intl.NumberFormat('en-US',{style:'percent',maximumFractionDigits:1}).format(x);
  function opponentName(bot) {
    return bot.ranking?'#'+bot.ranking.rank+' '+bot.name+' · '+percent(bot.ranking.winRate):bot.name;
  }
  function opponentDetails(bot) {
    if(!bot)return '';
    const rating=bot.ranking;
    if(!rating)return bot.description??'';
    return '#'+rating.rank+' · '+rating.wins+'/'+rating.games+' wins · '+(bot.description??'');
  }
  function renderStandings() {
    const ranked=options.filter(o=>o.ranking&&o.available!==false);
    if(!ranked.length)return '';
    const meta=rankingPanel, labels=(meta?.opponents??[]).map(x=>typeof x==='string'?x:(x.name??x.id));
    const opponentContext=labels.every(x=>x==='planning')&&labels.length===3?'three Frozen Planning bots':
        (labels.length?labels.map(x=>x==='planning'?'Frozen Planning':x).join(', '):'the same fixed opponents');
    const count=ranked[0].ranking.games;
    return '<details class="cb-rank-card"><summary>Full skill rankings <span>'+ranked.length+' tested</span></summary><p>'+
      h(count)+' games per bot against '+h(opponentContext)+'. Seats rotated on the same boards. Ties share a rank; close scores are estimates, not definitive differences.</p>'+
      '<div class="cb-rank-scroll"><table><thead><tr><th scope="col">Rank</th><th scope="col">Opponent</th><th scope="col">Win rate</th><th scope="col">Wins</th></tr></thead><tbody>'+
      ranked.map(o=>'<tr><td>'+h(o.ranking.rank)+'</td><th scope="row">'+h(o.name)+'</th><td>'+h(percent(o.ranking.winRate))+'</td><td>'+h(o.ranking.wins)+'/'+h(o.ranking.games)+'</td></tr>').join('')+
      '</tbody></table></div></details>';
  }

  function renderSetup() {
    const available = options.filter(x=>x.available!==false && x.id != null);
    const groups=[...new Set(options.map(x=>x.ranking?'Ranked opponents':'Unrated opponents'))];
    const descriptions = selections.map(id=>opponentDetails(options.find(x=>idOf(x.id)===id)));
    const canStart=loaded && available.length && selections.length===3 && selections.every(s=>available.some(x=>idOf(x.id)===s)) && !pending;
    screen.innerHTML =
      '<section class="cb-lobby"><div class="cb-lobby-copy"><p class="cb-kicker">Play lab · Four players</p><h1>Take a seat at the board.</h1>'+
      '<p>Play a fresh board against three opponents of your choice. Try different lineups to see where each bot excels or struggles.</p>'+
      '<ul class="cb-perks"><li>Random board and seat</li><li>One human · three bots</li><li>First to 10 victory points</li></ul>'+renderStandings()+'</div>'+
      '<form class="cb-lobby-form" data-cb="lobby"><h2>Your opponents</h2><p>Choose three opponents. They’re listed strongest first by benchmark win rate. Your seat is randomized when you start.</p>'+
      [0,1,2].map(i=>'<div class="cb-seatchoice"><span class="cb-seatmark cb-seat-unassigned" aria-hidden="true">'+String.fromCharCode(65+i)+'</span><div><label for="cb-seat-'+i+'">Opponent '+(i+1)+'</label><select id="cb-seat-'+i+'" name="opponent'+i+'" data-seat="'+i+'" '+(!loaded||pending?'disabled':'')+'>'+
        (options.length ? groups.map(group=>'<optgroup label="'+h(group)+'">'+ options.filter(x=>(x.ranking?'Ranked opponents':'Unrated opponents')===group).map(x=>'<option value="'+h(x.id)+'" '+(selections[i]===idOf(x.id)?'selected ':'')+(x.available===false?'disabled ':'')+'>'+h(opponentName(x))+(x.available===false?' (unavailable)':'')+'</option>').join('')+'</optgroup>').join('') : '<option>'+ (loaded?'No opponents available':'Loading opponents…')+'</option>')+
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
    const pad=unit*1.40, X=minX-pad,Y=minY-pad,W=Math.max(unit,maxX-minX)+2*pad,H=Math.max(unit,maxY-minY)+2*pad;
    boardRatio=W/H;
    const point=(v)=>coords(v).join(',');
    const active=(type,tid)=>!waiting() && !trade && !overlayOpen() && legal.find(a=>subject(a.kind)===type&&matchTarget(a,type)===tid);
    const selectedKind=confirmation?subject(confirmation.kind):victimTile!==null?'robber':null;
    const selectedTarget=confirmation?matchTarget(confirmation,selectedKind):victimTile;
    const latest=game.lastMove;
    const recent=(kind,id)=>latest?.kind===kind&&idOf(latest?.target)===id;
    const selected=(kind,id)=>selectedKind===kind&&idOf(selectedTarget)===id;
    const markColor=(kind,id)=>selected(kind,id)?'#fbe6a4':seatColor(latest?.seat);
    alignConfirmation();
    function alignConfirmation(){
      if(!selectedKind||!present(selectedTarget)) {boardAnchor=null;return;}
      const id=idOf(selectedTarget); let target;
      if(selectedKind==='road'){
        const edge=edges.find(e=>idOf(e.id)===id);
        const va=byId.get(idOf(edge?.a)), vb=byId.get(idOf(edge?.b));
        if(va&&vb)target={x:(va.x+vb.x)/2,y:(va.y+vb.y)/2};
      } else if(selectedKind==='robber')target=tiles.find(t=>idOf(t.id)===id);
      else target=byId.get(id);
      boardAnchor=target?[(num(target.x)-X)/W*100,(num(target.y)-Y)/H*100]:null;
    }
    function actionAttrs(a) {
      return ' data-action="'+h(a.id)+'" aria-label="'+h(a.label)+'" tabindex="0" role="button"';
    }
    const tileShapes=tiles.map((t,i)=>{
      const [x,y]=coords(t);const key=resourceKey(t.resource),[name,,color]=resource(t.resource);const tid=idOf(t.id??i);
      const corners=(t.vertices??[]).map(v=>byId.get(idOf(v))).filter(Boolean);
      const poly=(corners.length===6?corners:[...vertices].sort((a,b)=>dist(t,a)-dist(t,b)).slice(0,6)).sort((a,b)=>Math.atan2(num(a.y)-y,num(a.x)-x)-Math.atan2(num(b.y)-y,num(b.x)-x));
      const a=active('robber',tid), marked=selected('robber',tid)||recent('robber',tid);
      const token=t.number!=null && num(t.number)>0;
      const dots=token ? Math.max(1, 6-Math.abs(7-num(t.number))) : 0;
      const robber=t.robber===true || (board.robber!=null && idOf(board.robber)===idOf(t.id??i));
      return '<g class="cb-tile'+(a?' cb-legal':'')+'"'+(a?actionAttrs(a):'')+'><title>'+h(name)+(token?' · '+h(t.number):'')+(robber?' · Robber':'')+'</title>'+
        '<polygon class="cb-tile-inset cb-terrain-'+h(key)+(marked?' cb-marked':'')+'" points="'+poly.map(point).join(' ')+'" fill="'+color+'" stroke="'+(marked?markColor('robber',tid):'#183643')+'" stroke-width="'+unit*(marked?.10:.045)+'" />'+
        '<g class="cb-tile-art" pointer-events="none" transform="translate('+(x-unit*(token?.27:.29))+' '+(y-unit*(token?.74:.29))+')">'+tableIcon(key,{size:unit*(token?.54:.58)})+'</g>'+
        (token?'<g class="cb-number-marker" pointer-events="none" aria-hidden="true" data-number="'+h(t.number)+'" transform="translate('+x+' '+y+') scale('+unit+')">'+
        '<circle cy=".20" r=".397" fill="#fff1d4" stroke="#775d39" stroke-width=".027"/>'+
        '<g class="cb-token '+(HOT.has(num(t.number))?'cb-hot':'')+'"><text y=".073" font-size=".43">'+h(t.number)+'</text>'+
        Array.from({length:dots},(_,j)=>'<circle class="cb-number-dot" cx="'+((j-(dots-1)/2)*.108).toFixed(3)+'" cy=".435" r=".043"/>').join('')+
        '</g></g>':'')+
        (robber?'<g class="cb-robber" transform="translate('+(x+unit*.51)+' '+(y-unit*.13)+') scale('+unit+')"><circle cy="-.09" r=".11"/><path d="M-.14 .20 Q-.11 -.03 0 -.03 Q.11 -.03 .14 .20 Z"/></g>':'')+
        '</g>';
    }).join('');
    const portsShapes=ports.map(p=>{
      const a=byId.get(idOf(p.a??p.vertices?.[0])),b=byId.get(idOf(p.b??p.vertices?.[1]));
      if (!a||!b) return '';
      const nx=(num(a.x)+num(b.x))/2,ny=(num(a.y)+num(b.y))/2;
      const dx=nx-(minX+maxX)/2,dy=ny-(minY+maxY)/2,l=Math.hypot(dx,dy)||1;
      const x=nx+dx/l*unit*.74,y=ny+dy/l*unit*.74;
      const icon=p.resource??'port', kind=p.resource?RESOURCES.indexOf(resourceKey(p.resource)):-1;
      const ratio=p.ratio??(p.resource==null?3:2);
      const mine=[a,b].some(v=>owned(v.owner)&&num(v.owner,-1)===human());
      const enabled=mine&&!waiting()&&!overlayOpen()&&bankTrades().some(v=>v.rate===ratio&&(kind<0||v.give===RESOURCES[kind]));
      const label=ratio+':1 '+(kind>=0?resource(RESOURCES[kind])[0]:'General')+' port'+(mine?' · yours':'');
      return '<g class="cb-port'+(mine?' cb-port-owned':'')+(enabled?' cb-port-usable':'')+'"'+
        (enabled?' role="button" tabindex="0" data-port-trade="'+kind+'" aria-label="'+h('Trade using '+label)+'"':'')+'><title>'+h(label)+'</title>'+
        '<path d="M'+point(a)+' L'+x+','+y+' L'+point(b)+'" fill="none" stroke-width="'+unit*.035+'"/>'+
        '<g transform="translate('+x+' '+y+') scale('+unit+')">'+
        '<rect class="cb-port-badge" x="-.54" y="-.275" width="1.08" height=".55" rx=".135"/>'+
        tableIcon(icon,{x:-.47,y:-.222,size:.444})+
        '<text x=".273" y=".018" font-size=".287" dominant-baseline="middle" text-anchor="middle">'+h(ratio)+':1</text></g></g>';
    }).join('');
    const roadShapes=edges.map((e,i)=>{
      const a=byId.get(idOf(e.a)),b=byId.get(idOf(e.b)); if(!a||!b)return '';
      const rid=idOf(e.id??i), choice=active('road',rid), legalRoad=choice && (!pick||pick==='road'),marked=selected('road',rid)||recent('road',rid);
      if(!owned(e.owner) && !legalRoad && !marked) return '';
      const [x1,y1]=coords(a),[x2,y2]=coords(b);
      const L=(width,stroke,cl='')=>'<line x1="'+x1+'" x2="'+x2+'" y1="'+y1+'" y2="'+y2+'" stroke-width="'+unit*width+'" stroke="'+stroke+'" stroke-linecap="round" class="'+cl+'"/>';
      return '<g class="'+(legalRoad?'cb-road-target':'cb-road')+'"'+(legalRoad?actionAttrs(choice):'')+'>'+
      (marked?L(.32,markColor('road',rid),'cb-marked-piece'):'')+(legalRoad?L(.49,'transparent','cb-hit')+L(.075,'#eef9f9','cb-road-highlight'):owned(e.owner)?L(.22,'#121827')+L(.145,seatColor(e.owner)):'')+'</g>';
    }).join('');
    const buildings=vertices.map((v,i)=>{
      const [x,y]=coords(v), settlement=active('settlement',idOf(v.id??i)),city=active('city',idOf(v.id??i)),
       choice=(pick==='city'?city:pick==='settlement'?settlement:pick?null:city??settlement);
      const vid=idOf(v.id??i),marked=selected('settlement',vid)||selected('city',vid)||recent('settlement',vid)||recent('city',vid);
      if(!choice&&!owned(v.owner)&&!marked)return '';
      const kind=keyOf(v.kind), color=seatColor(v.owner);
      const house=kind==='city'? 'M-.13 .09V-.17H.01V-.24L.23 -.08V.16H-.13Z M-.27 .16V-.05L-.14 -.15L-.015 -.05V.16Z':'M-.17 .13V-.04L0 -.20L.17 -.04V.13Z';
      return '<g class="'+(choice?'cb-vertex-target':'cb-building')+'"'+(choice?actionAttrs(choice):'')+' transform="translate('+x+' '+y+') scale('+unit+')">'+
        (marked?'<circle class="cb-marked-piece" r=".32" fill="none" stroke="'+(selectedKind?'#fbe6a4':seatColor(latest?.seat))+'" stroke-width=".082"/>':'')+(choice?'<circle class="cb-hit" r=".37" fill="transparent"/><circle class="cb-vertex-highlight" r=".13" fill="#e2ffed" stroke="#2a4946" stroke-width=".033"/>':'')+
        (owned(v.owner)?'<path d="'+house+'" fill="'+color+'" stroke="#1f3233" stroke-width=".04" stroke-linejoin="round"/>':'')+'</g>';
    }).join('');
    return '<svg class="cb-board-svg" viewBox="'+[X,Y,W,H].join(' ')+'" role="group" aria-label="Interactive Catan island board" style="--unit:'+unit+'"><defs><pattern id="cb-water" width="'+unit*.85+'" height="'+unit*.65+'" patternUnits="userSpaceOnUse"><path d="M0 '+unit*.36+' q'+unit*.09+' -'+unit*.06+' '+unit*.18+' 0 t'+unit*.18+' 0" stroke="#284d51" stroke-width="'+unit*.025+'" fill="none"/></pattern></defs><rect x="'+X+'" y="'+Y+'" width="'+W+'" height="'+H+'" rx="'+unit*.3+'" fill="url(#cb-water)"/>'+tileShapes+portsShapes+roadShapes+buildings+'</svg>';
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
      '<div class="cb-action-group"><button class="cb-action" type="button" data-pick="'+k+'" aria-pressed="'+(pick===k)+'" '+(pending?'disabled':'')+'>'+tableIcon(k,{size:18})+h(BUILDS[k]?.[0]??'Move robber')+'</button>'+
        (actions.length ? '<details class="cb-target-list"><summary>Choose a target from a list</summary><ul>'+ actions.map(a=>'<li><button type="button" data-action="'+h(a.id)+'" '+(pending?'disabled':'')+'>'+h(a.label)+' '+h(a.target!=null?'#'+(num(a.target)+1):'')+(a.detail?' · '+h(a.detail):'')+'</button></li>').join('')+'</ul></details>' : '')+'</div>').join('');
    const individual=legal.filter(a=>!subject(a.kind)||a.target==null);
    const canTrade=legal.some(a=>['offer','counter','bank'].includes(keyOf(a.kind)));
    return '<div class="cb-action-grid">'+grouped+
      individual.filter(a=>!['offer','counter','bank'].includes(keyOf(a.kind))).map(a=>'<button type="button" data-action="'+h(a.id)+'" class="cb-action '+(/^(end|pass|roll)/i.test(keyOf(a.kind)) ? 'cb-mainaction':'')+'" '+(pending?'disabled':'')+' aria-label="'+h(a.label)+'">'+tableIcon(a.kind,{size:18})+h(a.label)+(a.detail?'<small>'+h(a.detail)+'</small>':'')+'</button>').join('')+
      (canTrade?'<button type="button" class="cb-action" data-cb-cmd="trade" aria-controls="cb-trade-panel">'+tableIcon('trade',{size:18})+(legal.some(a=>keyOf(a.kind)==='counter')?'Counteroffer':'Trade')+'</button>':'')+'</div>'+
      (pick?'<p class="cb-target-hint">Select a highlighted '+({road:'edge',settlement:'intersection',city:'settlement',robber:'hex'}[pick]??'target')+' on the board.</p>':'');
  }

  function renderEditor() {
    if(!editor)return '';
    const hand=humanPlayer()?.resources;
    const need=editor.required ?? editor.count ?? game?.discardCount ?? Math.floor(RESOURCES.reduce((sum,k,i)=>sum+humanCount(hand,k,i),0)/2);
    const inputs=RESOURCES.map((key,i)=>{
      const [name]=resource(key),count=humanCount(hand,key,i);
      return '<div><label for="cb-give'+i+'">'+tableIcon(key,{size:19})+'<span>'+name+'</span></label><input id="cb-give'+i+'" type="number" inputmode="numeric" min="0" max="'+count+'" name="give'+i+'" value="0" required></div>';
    }).join('');
    return '<form class="cb-action-editor" data-cb="editor" aria-label="'+h(editor.label)+'"><h3>'+h(editor.label)+'</h3><p>Choose exactly '+h(need)+' resource card'+(need===1?'':'s')+' to discard.</p><div class="cb-trade-inputs">'+inputs+'</div>'+
      '<p class="cb-error" data-cb="formError" hidden></p><div class="cb-editor-buttons"><button class="cb-primary" type="submit">Discard cards</button><button type="button" data-cb-cmd="close-editor">Cancel</button></div></form>';
  }

  const bankTrades=()=>legal.filter(a=>keyOf(a.kind)==='bank'&&RESOURCES.includes(a.give)&&RESOURCES.includes(a.take)&&Number.isInteger(a.rate));
  const playerTrade=()=>legal.find(a=>['counter','offer'].includes(keyOf(a.kind)));
  const giveKind=()=>trade?.give.findIndex(n=>n>0)??-1;
  const takeKind=()=>trade?.take.findIndex(n=>n>0)??-1;

  const canStartTrade=()=>!waiting()&&!overlayOpen()&&Boolean(playerTrade()||bankTrades().length);
  const cardFor=i=>screen.querySelector('[data-trade-give="'+i+'"]:not(:disabled)');
  const tradeFocus=()=>screen.querySelector('#cb-trade-title');
  const nudgeTradeIntoView=()=>screen.querySelector('.cb-hand-tray')?.scrollIntoView({block:'nearest',inline:'nearest'});
  function startTrade(first=-1, useBank=false) {
    const outgoing=playerTrade();
    if(!canStartTrade())return;
    if(useBank&&trade){switchTradeMode('bank',first);return;}
    clearOverlay();pick='';
    const counter=keyOf(outgoing?.kind)==='counter';
    trade={target:counter?String(game.offer?.maker??outgoing.target??''):useBank||!outgoing?'bank':'all',
           counter,give:emptyBundle(),take:emptyBundle(),drafts:{},preferred:-1};
    if(first>=0&&mayGive(first)){trade.give[first]=1;trade.preferred=first;}
    renderGame();
    (useBank?screen.querySelector('.cb-trade-mode[aria-pressed=true]'):cardFor(first)??tradeFocus())?.focus({preventScroll:true});
    nudgeTradeIntoView();
  }
  function switchTradeMode(target,port=-1) {
    if(!trade||trade.counter||waiting()||(target!=='bank'&&!playerTrade()))return;
    const mode=trade.target==='bank'?'bank':'players', next=target==='bank'?'bank':'players';
    if(mode===next&&port<0)return;
    trade.drafts[mode]={give:trade.give.slice(),take:trade.take.slice(),target:trade.target};
    const draft=trade.drafts[next];
    if(next==='bank'){
      const source=port>=0?trade:draft??{give:emptyBundle(),take:emptyBundle()};
      const available=bankTrades();
      const compatible=i=>i>=0&&available.some(a=>a.give===RESOURCES[i]);
      const g=[port,trade.preferred,...RESOURCES.map((_,i)=>i)]
          .find(i=>compatible(i)&&(i===port||source.give[i]>0))??-1;
      const rate=available.find(a=>a.give===RESOURCES[g])?.rate??0;
      const incoming=source.take.slice();
      const outgoing=g<0?0:source.give[g];
      trade.give=emptyBundle();trade.take=emptyBundle();
      if(g>=0){
        trade.give[g]=Math.min(rate,outgoing||1);
        const t=incoming.findIndex((n,i)=>n&&available.some(a=>a.give===RESOURCES[g]&&a.take===RESOURCES[i]));
        if(t>=0)trade.take[t]=1;
      } else if(draft) {
        const t=incoming.findIndex((n,i)=>n&&available.some(a=>a.take===RESOURCES[i]));
        if(t>=0)trade.take[t]=1;
      }
      trade.target='bank';
    }else{
      if(draft){trade.give=draft.give.slice();trade.take=draft.take.slice();}
      trade.target=draft?.target??'all';
    }
    renderGame();
    screen.querySelector('.cb-trade-mode[aria-pressed=true]')?.focus({preventScroll:true});
    nudgeTradeIntoView();
  }
  function bankMatch(){
    if(trade?.target!=='bank')return null;
    const g=giveKind(),t=takeKind();
    if(g<0||t<0||totalCards(trade.take)!==1||totalCards(trade.give)!==trade.give[g])return null;
    return bankTrades().find(a=>a.give===RESOURCES[g]&&a.take===RESOURCES[t]&&a.rate===trade.give[g])??null;
  }
  function bankAllowed(g,t) {
    return bankTrades().some(a=>(g<0||a.give===RESOURCES[g])&&(t<0||a.take===RESOURCES[t]));
  }
  function mayGive(i) {
    if(!trade||waiting()||trade.take[i]||trade.give[i]>=humanCount(humanPlayer()?.resources,RESOURCES[i],i))return false;
    if(trade.target!=='bank')return true;
    const g=giveKind(),t=takeKind();
    return (g<0||g===i)&&bankAllowed(i,t)&&bankTrades().some(a=>a.give===RESOURCES[i]&&a.rate>trade.give[i]);
  }
  function mayTake(i) {
    if(!trade||waiting()||trade.give[i]||trade.take[i]>=19)return false;
    return trade.target!=='bank'||bankAllowed(giveKind(),i);
  }
  function tradeCard(key,count,{label,attr,i,disabled=false,checked=null}){
    return '<button type="button" class="cb-trade-card" '+attr+'="'+i+'" aria-label="'+h(label)+'" '+(checked==null?'':'aria-pressed="'+checked+'" ')+(disabled?'disabled':'')+'>'+
           resourceCard(key,{count,label:resource(key)[0]})+'</button>';
  }
  function renderTrade(){
    if(!trade)return '';
    const bank=trade.target==='bank', g=giveKind();
    const count=totalCards(trade.give), want=totalCards(trade.take);
    const ready=bank?!!bankMatch():Boolean(playerTrade()&&count&&want&&(!trade.counter||present(game.offer?.maker)));
    const rate=g<0?null:bankTrades().find(a=>a.give===RESOURCES[g])?.rate;
    const switcher=trade.counter?'':'<div class="cb-trade-mode-picker" role="group" aria-label="Trade mode">'+
      '<button type="button" class="cb-trade-mode" data-cb-cmd="trade-players" aria-pressed="'+!bank+'" '+(playerTrade()?'':'disabled')+'>Players</button>'+
      '<button type="button" class="cb-trade-mode" data-cb-cmd="trade-bank" aria-pressed="'+bank+'">Bank / port</button></div>';
    const destination=trade.counter?'<p>Countering '+nameHtml(num(trade.target,-1))+'</p>':
      bank?'':'<label class="cb-trade-destination">Offer to <select id="cb-trade-target" data-trade-target><option value="all"'+(trade.target==='all'?' selected':'')+'>All opponents</option>'+
        others().map(i=>'<option value="'+i+'"'+(trade.target===String(i)?' selected':'')+' style="color:'+seatColor(i)+'">'+h(labelOf(i))+'</option>').join('')+'</select></label>';
    const picked=(cards,side)=>cards.map((n,i)=>!n?'':tradeCard(RESOURCES[i],n,
      {label:'Remove one '+resource(RESOURCES[i])[0]+' from '+side,attr:'data-trade-'+side+'-remove',i})).join('');
    const hint=bank?(!bankTrades().length?'Not enough cards for a bank or port exchange.':rate?'Your rate: '+rate+':1'+(rate<4?' at an owned port.':' at the bank.'): 'Pick a stack you can exchange, then pick one card to receive.') :
      'Click cards in your hand to add them. Click a selected card to remove one.';
    const topUp=bank&&rate&&count<rate?'<button type="button" class="cb-trade-fill" data-cb-cmd="fill-bank">Add '+(rate-count)+' more '+h(resource(RESOURCES[g])[0])+'</button>':'';
    return '<section class="cb-trade-panel" id="cb-trade-panel" aria-labelledby="cb-trade-title"><div class="cb-trade-head"><h3 id="cb-trade-title" tabindex="-1">'+(trade.counter?'Counteroffer':'Trade cards')+'</h3>'+switcher+'</div>'+
      '<h4 class="cb-trade-palette-title">Choose cards to receive</h4><div class="cb-trade-row cb-trade-palette">'+RESOURCES.map((key,i)=>tradeCard(key,null,
          {label:'Receive '+resource(key)[0],attr:'data-trade-take',i,disabled:!mayTake(i),checked:bank?Boolean(trade.take[i]):null})).join('')+'</div>'+
      '<div class="cb-trade-picked"><div><h4><span class="cb-trade-in" aria-hidden="true">↓</span> You receive</h4><div class="cb-trade-row">'+(picked(trade.take,'take')||'<span class="cb-muted">Pick from the cards above.</span>')+'</div></div>'+
      '<div><h4><span class="cb-trade-out" aria-hidden="true">↑</span> You give</h4><div class="cb-trade-row">'+(picked(trade.give,'give')||'<span class="cb-muted">Tap a card in your hand.</span>')+topUp+'</div></div></div>'+
      '<div class="cb-trade-subhead">'+destination+'<p class="cb-trade-help">'+h(hint)+'</p></div>'+
      '<div class="cb-editor-buttons"><button type="button" class="cb-primary" data-cb-cmd="send-trade" '+(ready?'':'disabled')+'>'+(bank?(rate&&rate<4?'Trade at port':'Trade with bank'):trade.counter?'Send counteroffer':'Send trade')+'</button><button type="button" data-cb-cmd="clear-trade" '+(count||want?'':'disabled')+'>Clear</button><button type="button" data-cb-cmd="cancel-trade">Cancel</button></div></section>';
  }

  function changeTradeCard(trigger){
    const moves=[['tradeGive','give',1],['tradeTake','take',1],['tradeGiveRemove','give',-1],['tradeTakeRemove','take',-1]];
    const spec=moves.find(([k])=>trigger.dataset[k]!=null);
    if(!trade||!spec||trigger.disabled||waiting())return;
    const [k,side,delta]=spec,i=num(trigger.dataset[k],-1);
    if(i<0||i>4||(delta>0 && !(side==='give'?mayGive(i):mayTake(i))))return;
    if(side==='take'&&delta>0&&trade.target==='bank'){
      const chosen=trade.take[i];
      trade.take=emptyBundle();
      trade.take[i]=chosen?0:1;
    }else{
      trade[side][i]=Math.max(0,trade[side][i]+delta);
      if(side==='give'&&delta>0)trade.preferred=i;
    }
    renderGame();
    const attr=k.replace(/[A-Z]/g,x=>'-'+x.toLowerCase());
    (screen.querySelector('[data-'+attr+'="'+i+'"]:not(:disabled)')??screen.querySelector('#cb-trade-title'))?.focus({preventScroll:true});
  }
  function sendTrade(){
    if(!trade||waiting())return;
    if(trade.target==='bank'){
      const a=bankMatch();
      if(a){trade=null;act(a,undefined,true);}
      return;
    }
    const a=playerTrade(), give=trade.give.slice(),take=trade.take.slice();
    const target=trade.counter?game.offer?.maker:trade.target==='all'?null:Number(trade.target);
    if(!a||!totalCards(give)||!totalCards(take)||give.some((n,i)=>n&&take[i])||(trade.counter&&!present(target)))return;
    trade=null;
    act(a,[target,give,take],true);
  }

  function renderVictim() {
    const choices=legal.filter(a=>subject(a.kind)==='robber'&&matchTarget(a,'robber')===victimTile);
    return '<h3 id="cb-confirm-title">Steal from which player?</h3><div class="cb-victims">'+choices.map(a=>
      '<button type="button" data-victim="'+h(a.id)+'" class="cb-victim" style="'+seatStyle(a.victim)+'"><span class="cb-victim-ring"></span>'+nameHtml(a.victim, labelOf(a.victim))+'</button>').join('')+'</div><button type="button" data-cb-cmd="close-editor">Cancel</button>';
  }
  function renderConfirm() {
    const a=confirmation, spatial=a&&subject(a.kind);
    const k=keyOf(a?.kind), info=spatial==='robber'&&present(a.victim)?'Steal a card from '+nameHtml(a.victim)+'.':h(a?.detail??BUILDS[k==='buy'?'dev':spatial]?.[1]??'');
    const cost=keyOf(game.phase).startsWith('setup')||game.phase==='free_road'?'No resource cost':null;
    return '<h3 id="cb-confirm-title">'+h(a.label)+'</h3>'+(cost&&spatial!=='robber'?'<p>'+cost+'</p>':info?'<p>'+info+'</p>':'')+
      '<div class="cb-confirm-buttons"><button type="button" class="cb-confirm-go" data-confirm="'+h(a.id)+'">'+tableIcon('confirm',{size:19})+' Confirm</button><button type="button" data-cb-cmd="close-editor">'+tableIcon('cancel',{size:16})+' Cancel</button></div>';
  }
  function renderCardMenu() {
    const choices=legal.filter(a=>keyOf(a.kind)===cardMenu.key);
    return '<h3 id="cb-confirm-title">'+h(cardMenu.label)+'</h3><div class="cb-card-choices">'+choices.map(a=>'<button type="button" data-action="'+h(a.id)+'">'+h(a.detail??a.label)+'</button>').join('')+'</div><button type="button" data-cb-cmd="close-editor">Cancel</button>';
  }
  function boardDeck() {
    const svg=boardSvg(game.board), anchored=boardAnchor&&!editor&&!cardMenu;
    const coords=anchored?' style="--anchor-x:'+boardAnchor[0]+'%;--anchor-y:'+boardAnchor[1]+'%"':'';
    const overlay=overlayOpen()?'<div class="cb-board-veil" data-cb-cmd="close-editor" aria-hidden="true"></div><section role="dialog" '+(editor?'aria-label="Choose cards"':'aria-labelledby="cb-confirm-title"')+' class="cb-board-overlay '+(anchored?'cb-anchored':'cb-centered')+'"'+coords+'>'+
      (editor?renderEditor():cardMenu?renderCardMenu():confirmation?renderConfirm():renderVictim())+'</section>':'';
    return '<div class="cb-board-space" style="--board-ratio:'+boardRatio.toFixed(4)+'">'+svg+overlay+'</div>';
  }

  function handRate(i){
    const board=game.board;
    const owned=new Set((board?.vertices??[]).filter(v=>v.owner!=null&&num(v.owner,-1)===human()).map(v=>idOf(v.id)));
    return (board?.ports??[]).reduce((r,p)=>
      (owned.has(idOf(p.a??p.vertices?.[0]))||owned.has(idOf(p.b??p.vertices?.[1])))&&
      (p.resource==null||resourceKey(p.resource)===RESOURCES[i])?Math.min(r,p.ratio??(p.resource==null?3:2)):r,4);
  }
  function renderHand(hand) {
    const cards=RESOURCES.map((key,i)=>{
      const count=humanCount(hand,key,i);
      if(count<=0)return '';
      const n=trade?trade.give[i]:0;
      if(count<=n)return '';
      const display=resourceCard(key,{count:count-n,label:resource(key)[0]})+
        (trade?.target==='bank'?'<span class="cb-hand-rate">'+handRate(i)+':1</span>':'');
      return (trade||canStartTrade())?'<button class="cb-card-pile cb-hand-trade" type="button" data-trade-give="'+i+'" data-count="'+Math.min(count-n,4)+'" aria-controls="cb-trade-panel" aria-label="'+(!trade?'Start trade with ':'Give ')+h(resource(key)[0])+', '+(count-n)+' available" '+(!trade||mayGive(i)?'':'disabled')+'>'+display+'</button>':
        '<div class="cb-card-pile" data-count="'+Math.min(count,4)+'">'+display+'</div>';
    }).join('');
    const dev=humanPlayer()?.devHand??(humanPlayer()?.devCards??[]).map(label=>({key:label.toLowerCase(),label}));
    const clickable=dev.map(c=>{
      const eligible=!waiting()&&!c.locked&&!c.passive&&legal.some(a=>keyOf(a.kind)===c.key);
      return eligible?'<button type="button" class="cb-dev-trigger" data-card="'+h(c.key)+'" aria-label="Play '+h(c.label)+'">'+developmentCard(c.key,{label:c.label,locked:c.locked})+'</button>':
        developmentCard(c.key,{label:c.label,locked:c.locked});
    }).join('');
    const handCount=RESOURCES.reduce((sum,k,i)=>sum+humanCount(hand,k,i)-(trade?.give[i]??0),0);
    return '<section class="cb-panel cb-hand-tray"><div class="cb-hand-label"><h2>Your hand</h2><span>'+handCount+' resource'+(handCount===1?'':'s')+'</span></div><div class="cb-card-row" aria-label="Resource cards">'+(cards||'<p class="cb-muted cb-empty-hand">'+(trade?'No cards left to give.':'No resource cards yet.')+'</p>')+'</div>'+
      (!trade&&cards&&canStartTrade()?'<p class="cb-hand-trade-hint">Click a resource card to start a trade.</p>':'')+renderTrade()+
      '<div class="cb-hand-label cb-dev-label"><h2>Development cards</h2><span>'+dev.length+' card'+(dev.length===1?'':'s')+'</span></div><div class="cb-card-row" aria-label="Development cards">'+(clickable||'<p class="cb-muted cb-empty-hand">No development cards yet.</p>')+'</div></section>';
  }

  function renderReplay() {
    const latest=game.lastMove;
    if(!botTurn()&&(!latest||latest.seat===human()))return '<div class="cb-move-strip cb-move-empty"><span>Moves will appear here as they happen.</span></div>';
    const controls=botTurn()?'<div class="cb-replay-controls">'+
      '<button type="button" data-cb-cmd="pause">'+(paused?'Resume':'Pause')+'</button>'+
      (paused?'<button type="button" data-cb-cmd="step">Next move</button>':'')+
      '<button type="button" data-cb-cmd="skip">Skip to my turn</button></div>':'';
    let message=nameHtml(game.actor)+' <span>is thinking…</span>';
    if(latest&&latest.seat!==human()){
      const peer=present(latest.victim)?' and stole from '+nameHtml(latest.victim):
        present(latest.targetSeat)?' to '+nameHtml(latest.targetSeat):'';
      message=nameHtml(latest.seat)+' <span>'+coloredLog(latest.label?.replace(/^(.)/,letter=>letter.toLowerCase()))+peer+'</span>';
    }
    return '<div class="cb-move-strip" data-last-move="'+h(latest?.sequence??'')+'"><div class="cb-move-status">'+tableIcon(latest?.kind??'thinking',{size:20})+'<span>'+message+'</span></div>'+controls+'</div>';
  }

  function renderOffer() {
    const o=game.offer;
    if(!o)return '';
    const describe=(counts)=>RESOURCES.map((key,i)=>{const n=humanCount(counts,key,i);return n?n+' '+resource(key)[0].toLowerCase():'';}).filter(Boolean).join(', ') || 'nothing';
    return '<div class="cb-live-offer"><strong>'+nameHtml(o.maker)+' offers a trade'+(o.accepted?' · accepted':'')+'</strong><p>'+nameHtml(o.maker)+' gives '+h(describe(o.give))+' and asks for '+h(describe(o.take))+'.</p></div>';
  }
  function gameBanner() {
    if (game.winner!=null && game.winner!==false && num(game.winner,-1)>=0) return num(game.winner,-1)===human()?'You won!':labelOf(num(game.winner))+' wins';
    if (game.finished || keyOf(game.phase)==='finished' || keyOf(game.phase)==='game_over') return 'Game over';
    if (pending) return 'Resolving the turn…';
    if (legal.length || num(game.actor??game.activePlayer,-1)===human()) return 'Your move';
    return labelOf(game.activePlayer)+' is playing';
  }

  function renderGame() {
    if (!game) return;
    const oldHistory=screen.querySelector('.cb-history');
    if(oldHistory)historyOpen=oldHistory.open;
    const focusCmd=screen.contains(document.activeElement)?document.activeElement?.dataset?.cbCmd:null;
    legal = Array.isArray(game.actions) ? game.actions.filter(a=>a&&a.id!=null) : [];
    if (pick && !legal.some(a=>subject(a.kind)===pick)) pick='';
    const status=gameBanner(), hand=humanPlayer()?.resources;
    const statusHtml=game.winner!=null&&game.winner!==human()?nameHtml(game.winner)+' wins':botTurn()?nameHtml(game.actor)+(paused?' is paused':' is playing'):h(status);
    const combinedStatus = legal.length&&game.hint&&!waiting() ? game.hint : (
      botTurn()?'Watch each move, or skip straight to your turn.':pending?'Applying your choice…':
      (keyOf(game.phase).includes('setup')?'Choose a starting spot, then confirm it on the board.':
      (legal.length?'Choose an action or select a highlighted spot.':'The game ends when a player reaches ten points.')));
    const playerCards=(game.players??[]).map((p,i)=>{
      const details=[p.roads!=null&&h(p.roads)+' roads',p.knights!=null&&h(p.knights)+' knights'].filter(Boolean);
      const handSize=num(p.handSize??p.resourceCount??(typeof p.resources==='number'?p.resources: (Array.isArray(p.resources)?p.resources.reduce((s,b)=>s+num(b),0):0)));
      return '<article class="cb-player '+(num(game.actor??game.activePlayer,-1)===i?'cb-player-current':'')+'" style="'+seatStyle(i)+'"><div><span class="cb-player-name">'+nameHtml(i,p.name??labelOf(i))+'</span><span class="cb-player-meta">'+(i===human()?'Human':h(p.policy??p.botId?.replaceAll('-',' ')??'Bot'))+'</span></div><strong title="Victory points">'+h(p.vp??p.points??0)+' <small>VP</small></strong><span class="cb-player-stats">'+handSize+' resources'+((p.devCount!=null||p.devCards!=null)?' · '+h(p.devCount??(Array.isArray(p.devCards)?p.devCards.length:p.devCards))+' dev':'')+(details.length?' · '+details.join(' · '):'')+(p.longestRoad?' · Longest Road':'')+(p.largestArmy?' · Largest Army':'')+'</span></article>';
    }).join('');
    const history=(game.history??[]).slice(-100).reverse().map(e=>'<li><span style="'+seatStyle(e?.seat)+'" class="cb-logdot"></span><span>'+coloredLog(typeof e==='string'?e:e.text??e.message)+'</span></li>').join('');
    screen.innerHTML = '<section class="cb-game"><header class="cb-game-head"><div><p class="cb-kicker">Play lab · Table '+h(game.seed??'—')+'</p><h1>Catan table</h1><p class="cb-you-seat">You’re in '+nameHtml(human(), 'seat '+(human()+1))+'.</p></div><div class="cb-game-top-buttons"><button type="button" data-cb-cmd="setup" '+(waiting()?'disabled':'')+'>Change lineup</button></div></header>'+
      '<div class="cb-players" aria-label="Players">'+playerCards+'</div>'+
      '<div class="cb-game-layout"><div class="cb-table-main"><section class="cb-board-card" aria-label="Game board"><div class="cb-board-head"><div><strong>'+statusHtml+'</strong><p>'+h(combinedStatus)+'</p></div><div class="cb-dice" aria-label="Last dice roll">'+tableIcon('dice',{size:23})+' '+h(diceText(game.dice))+'</div></div>'+
      renderReplay()+boardDeck()+'<div class="cb-board-foot"><span>Turn '+h(game.turn??'—')+'</span><span>'+h(keyOf(game.phase).replaceAll('_',' '))+'</span><span>Board '+h(game.seed??'—')+'</span></div></section>'+renderHand(hand)+'</div>'+
      '<aside class="cb-side"><section class="cb-panel cb-actions-panel"><h2>Actions</h2>'+
      renderOffer()+(error?'<p class="cb-error" role="alert">'+h(error)+'</p>':'')+
      (trade?'<p class="cb-muted">Choose cards using the trade panel in your hand.</p>':overlayOpen()?'<p class="cb-muted">Confirm or cancel on the board.</p>':legal.length?actionGroups():botTurn()?'<p class="cb-muted">The bots are taking their turns.</p>':pending?'<p>Waiting for the simulator…</p>':'<p>No legal actions to take.</p>')+
      '</section></aside></div>'+
      '<details class="cb-panel cb-history" '+(historyOpen?'open':'')+'><summary>Game history <span>'+h((game.history??[]).length)+((game.history??[]).length===1?' event':' events')+'</span></summary><ol aria-label="Latest events first">'+(history||'<li>No events yet.</li>')+'</ol></details></section>';
    if(focusCmd&&!overlayOpen())screen.querySelector('[data-cb-cmd="'+CSS.escape(focusCmd)+'"]:not(:disabled)')?.focus({preventScroll:true});
    if(botTurn()&&game.lastMove&&game.lastMove.seat!==human()) say(labelOf(game.lastMove.seat)+': '+game.lastMove.label);
    else say(status);
  }

  async function catalog() {
    pending=true;loaded=false;error='';renderSetup();
    try {
      const result=await engine.catalog();
      if(!alive)return;
      rankingPanel=result?.rankingPanel??null;
      options=(Array.isArray(result)?result:(result?.opponents??result?.models??[])).slice()
        .sort((a,b)=>(a.ranking?.rank??Infinity)-(b.ranking?.rank??Infinity)||a.name.localeCompare(b.name));
      const preferred=options.filter(x=>x.available!==false && x.id!=null);
      selections=[0,1,2].map((i)=>idOf(preferred[i%preferred.length]?.id));
    } catch(e) { if(alive){options=[];report(e);} }
    finally { if(alive){pending=false;loaded=true;if(mode==='setup')renderSetup();} }
  }

  async function start() {
    if (pending || !loaded || selections.some(x=>!x)) return;
    pending=true;error='';renderSetup();say('Dealing the board…');
    try {
      const snapshot=await engine.start({opponents:[...selections],seed:randomSeed(),humanSeat:randomSeed()&3});
      if (!alive) return;
      if (!snapshot?.board) throw new Error('The simulator did not return a game board.');
      if (qa) qaMatchId=crypto.randomUUID();
      game=snapshot;saved=snapshot;mode='game';pick='';paused=false;historyOpen=false;clearChoice();
    } catch(e) { if(alive)report(e); }
    finally{if(alive){pending=false;(mode==='setup'?renderSetup:renderGame)();scheduleBeat();}}
  }

  function openBoardDialog() {
    renderGame();
    const overlay=screen.querySelector('.cb-board-overlay');
    if(overlay)overlay.scrollIntoView({block:'nearest',inline:'nearest'});
    overlay?.querySelector('button,input,select')?.focus({preventScroll:true});
  }

  async function act(a, args, confirmed=false) {
    if (waiting() || !a) return;
    const kind=keyOf(a.kind), spatial=subject(a.kind);
    if(!confirmed&&args===undefined){
      if(formKind(a.kind)){clearOverlay();editor=a;openBoardDialog();return;}
      if(spatial==='robber'&&victimTile===null){
        const target=matchTarget(a,'robber');
        const alternatives=legal.filter(c=>subject(c.kind)==='robber'&&matchTarget(c,'robber')===target);
        if(alternatives.length>1){clearOverlay();victimTile=target;openBoardDialog();return;}
      }
      if(spatial||['buy','knight','roads','plenty','monopoly','bank','accept','confirm'].includes(kind)){
        clearOverlay();confirmation=a;openBoardDialog();return;
      }
    }
    error='';pending=true;clearOverlay();pick='';renderGame();
    try{
      const next=await engine.act(args===undefined?a.id:{id:a.id,args});
      if(alive&&next?.board){game=next;saved=next;}
      else if(alive)throw new Error('The simulator did not return a game state.');
    }catch(e){if(alive)report(e);}
    finally{
      if(alive){
        pending=false;renderGame();scheduleBeat();
        if(spatial&&!botTurn()&&confirmed) screen.querySelector('svg [data-action], .cb-mainaction')?.focus({preventScroll:true});
      }
    }
  }

  function qaState() {
    if (!alive || !tableVisible || mode !== 'game') return {status:'none'};
    const revision = game.lastMove?.sequence ?? 0;
    let status = 'ready';
    if (present(game.winner)) status = 'finished';
    else if (error) status = 'error';
    else if (waiting() || !legal.length) status = 'waiting';
    return {status, matchId:qaMatchId, revision, error};
  }

  function checkQaDecision({matchId, revision}) {
    const current = qaState();
    if (current.status !== 'ready' || matchId !== current.matchId || revision !== current.revision) {
      throw new Error('The board changed. Press Play to resume.');
    }
  }

  const qaController = qa ? {
    inspect:qaState,
    async choose(request) {
      checkQaDecision(request);
      return engine.qaChoose(request.revision);
    },
    async submit(request) {
      checkQaDecision(request);
      const action = legal.find(entry => entry.id === request.action?.id);
      if (!action) throw new Error('The selected move is no longer legal.');
      await act(action,request.action.args,true);
      const current = qaState();
      if (error || current.revision !== request.revision+1) throw new Error(error || 'The move was not acknowledged.');
      return current;
    },
  } : undefined;

  function cmd(name) {
    if(name==='pause'&&botTurn()){
      paused=!paused;
      if(paused)clearTimeout(beatTimer);
      else error='';
      renderGame();scheduleBeat();return;
    }
    if(name==='skip'&&botTurn()){paused=false;advanceBots(true);return;}
    if(name==='step'&&botTurn()&&paused){advanceBots(false);return;}
    if(pending||botTurn())return;
    if(name==='trade'){startTrade();return;}
    if(name==='trade-bank'||name==='trade-players'){switchTradeMode(name==='trade-bank'?'bank':'all');return;}
    if(name==='fill-bank'&&trade?.target==='bank'){
      const g=giveKind(), rate=bankTrades().find(a=>a.give===RESOURCES[g])?.rate;
      if(rate){trade.give[g]=rate;renderGame();(screen.querySelector('[data-cb-cmd=send-trade]:not(:disabled)')??screen.querySelector('[data-trade-take]:not(:disabled)'))?.focus({preventScroll:true});}
      return;
    }
    if(name==='send-trade'){sendTrade();return;}
    if(name==='clear-trade'&&trade){trade.give=emptyBundle();trade.take=emptyBundle();renderGame();screen.querySelector('#cb-trade-title')?.focus({preventScroll:true});return;}
    if(name==='cancel-trade'){const g=trade?.preferred??-1;trade=null;renderGame();(cardFor(g)??screen.querySelector('[data-cb-cmd=trade]'))?.focus({preventScroll:true});return;}
    if(name==='retry')catalog();
    if(name==='setup'){mode='setup';saved=game;error='';clearChoice();renderSetup();}
    if(name==='return'){mode='game';game=saved;error='';renderGame();scheduleBeat();}
    if(name==='close-editor'){clearOverlay();renderGame();screen.querySelector(pick?'[data-pick="'+CSS.escape(pick)+'"]':'svg [data-action], .cb-mainaction')?.focus({preventScroll:true});}
  }

  function click(e) {
    const trigger=e.target.closest('[data-action],[data-victim],[data-confirm],[data-pick],[data-card],[data-cb-cmd],[data-trade-give],[data-trade-take],[data-trade-give-remove],[data-trade-take-remove],[data-port-trade]');
    if(!trigger||!container.contains(trigger))return;
    if(trigger.dataset.cbCmd){cmd(trigger.dataset.cbCmd);return;}
    if(waiting())return;
    if(trigger.dataset.portTrade!=null){startTrade(num(trigger.dataset.portTrade,-1),true);return;}
    if(trade){changeTradeCard(trigger);return;}
    if(trigger.dataset.tradeGive!=null){startTrade(num(trigger.dataset.tradeGive,-1));return;}
    if(trigger.dataset.card){
      const k=trigger.dataset.card, choices=legal.filter(a=>keyOf(a.kind)===k);
      if(choices.length===1){act(choices[0]);return;}
      if(choices.length>1){clearOverlay();cardMenu={key:k,label:trigger.getAttribute('aria-label')};openBoardDialog();}return;
    }
    if(trigger.dataset.pick){
      const kind=trigger.dataset.pick;clearOverlay();pick=pick===kind?'':kind;renderGame();
      if(pick&&globalThis.matchMedia?.('(max-width: 800px)').matches)screen.querySelector('.cb-board-card')?.scrollIntoView({block:'nearest'});
      screen.querySelector('[data-pick="'+kind+'"]')?.focus({preventScroll:true});return;
    }
    const a=legal.find(a=>idOf(a.id)===(trigger.dataset.action??trigger.dataset.victim??trigger.dataset.confirm));
    if(!a)return;
    if(present(trigger.dataset.confirm)&&confirmation?.id===a.id){act(a,undefined,true);return;}
    if(present(trigger.dataset.victim)&&victimTile!==null){clearOverlay();confirmation=a;openBoardDialog();return;}
    if(trigger.dataset.action)act(a);
  }
  function keyboard(e) {
    if(e.key==='Escape'&&trade){e.preventDefault();cmd('cancel-trade');return;}
    if(e.key==='Escape'&&overlayOpen()){e.preventDefault();cmd('close-editor');return;}
    if(e.target.namespaceURI!=='http://www.w3.org/2000/svg' || !e.target.matches('[data-action],[data-port-trade]') || !['Enter',' '].includes(e.key))return;
    e.preventDefault();click(e);
  }

  function change(e) {
    if(e.target.hasAttribute('data-trade-target')&&trade&&!trade.counter){
      const target=e.target.value;
      trade.target=target;renderGame();screen.querySelector('#cb-trade-target')?.focus({preventScroll:true});return;
    }
    if(e.target.dataset.seat!=null){
      const i=num(e.target.dataset.seat);
      selections[i]=e.target.value;
      const node=screen.querySelector('[data-cb-desc="'+i+'"]');
      if(node)node.textContent=opponentDetails(options.find(x=>idOf(x.id)===selections[i]));
    }
  }
  function submit(e) {
    const type=e.target.dataset.cb;
    if(!['lobby','editor'].includes(type))return;
    e.preventDefault();
    if(type==='lobby'){start();return;}
    if(!editor||pending)return;
    const form=new FormData(e.target);
    const give=RESOURCES.map((_,i)=>num(form.get('give'+i)));
    const need=editor.required??editor.count??game.discardCount??Math.floor(RESOURCES.reduce((s,k,i)=>s+humanCount(humanPlayer()?.resources,k,i),0)/2);
    if(totalCards(give)!==need){const n=e.target.querySelector('[data-cb=formError]');n.hidden=false;n.textContent='Choose exactly '+need+' cards.';say(n.textContent);return;}
    act(editor,give);
  }

  container.addEventListener('click',click);container.addEventListener('keydown',keyboard);container.addEventListener('change',change);container.addEventListener('submit',submit);
  renderSetup();
  let started=false;
  return {qa:qaController,activate(){tableVisible=true;if(!started){started=true;catalog();}else if(mode==='game')scheduleBeat();},deactivate(){tableVisible=false;clearTimeout(beatTimer);},destroy(){alive=false;clearTimeout(beatTimer);container.removeEventListener('click',click);container.removeEventListener('keydown',keyboard);container.removeEventListener('change',change);container.removeEventListener('submit',submit);container.replaceChildren();}};
}
