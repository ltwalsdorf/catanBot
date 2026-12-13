(() => {
  if (location.origin !== 'https://colonist.io' || document.getElementById('catanbot-colonist-reader')) return;

  const host=document.createElement('div');
  host.id='catanbot-colonist-reader';
  host.style.cssText='all:initial;position:fixed;top:12px;left:12px;z-index:2147483647;';
  const shadow=host.attachShadow({mode:'closed'});
  shadow.innerHTML=`
    <style>
      section {box-sizing:border-box;width:min(265px,100vw);padding:10px 12px;border-radius:10px;
        border:1px solid #506878;background:#172630;color:#f5fafb;box-shadow:0 6px 20px #10232c77;
        font:14px system-ui,sans-serif}
      header {display:flex;gap:8px;align-items:center;cursor:grab;user-select:none;touch-action:none}
      header span {color:#9db5c0;font-size:18px}
      button {width:100%;padding:6px;margin-top:7px;border:0;border-radius:5px;background:#a3e6cb;
        color:#142b25;font:inherit;font-weight:700;cursor:pointer}
      p,details {margin:7px 0 0;color:#d1e0e6;font-size:12px}
      summary {cursor:pointer} pre {max-height:180px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere}
      form {display:grid;gap:5px;margin-top:5px}
      form input,form select {box-sizing:border-box;width:100%;font:inherit;color:#f5fafb;background:#243c4a;
        border:1px solid #506878;border-radius:4px;padding:5px}
      form label {display:grid;gap:2px} [hidden] {display:none!important}
    </style>
    <section aria-label="Colonist screen reader">
      <header><span aria-hidden="true">⠿</span><strong>Colonist screen reader</strong></header>
      <button type="button">Read match</button>
      <p role="status">Start a four-player Bots match.</p>
      <details hidden><summary>Observed state</summary><pre></pre></details>
      <details data-controls><summary>Test an action</summary>
        <form>
          <select name="action" aria-label="Practice action">
            <option value="roll">Roll dice</option>
            <option value="open_trade">Open trade</option>
            <option value="accept">Accept incoming offer</option>
            <option value="reject">Decline incoming offer</option>
            <option value="offer">Propose player trade</option>
            <option value="bank">Trade with bank or port</option>
            <option value="road">Place road</option>
            <option value="settlement">Place settlement</option>
            <option value="city">Upgrade to city</option>
          </select>
          <label data-trade hidden>Give <input name="give" placeholder="ore:1"></label>
          <label data-trade hidden>Get <input name="take" placeholder="wheat:1"></label>
          <label data-target hidden>Simulator edge or vertex ID <input name="target" type="number" min="0"></label>
          <button type="submit">Run action</button>
          <p role="status" data-result></p>
        </form>
      </details>
    </section>`;
  const handle=shadow.querySelector('header'), button=shadow.querySelector('button');
  const status=shadow.querySelector('p'), details=shadow.querySelector('details'), output=shadow.querySelector('pre');
  document.documentElement.append(host);

  let drag;
  handle.addEventListener('pointerdown',event=>{
    if (event.button!==0 || drag) return;
    handle.setPointerCapture(event.pointerId);
    const {left,top}=host.getBoundingClientRect();
    drag={id:event.pointerId,x:event.clientX-left,y:event.clientY-top};
  });
  handle.addEventListener('pointermove',event=>{
    if (drag?.id!==event.pointerId) return;
    const {width,height}=host.getBoundingClientRect();
    host.style.left=`${Math.max(0,Math.min(innerWidth-width,event.clientX-drag.x))}px`;
    host.style.top=`${Math.max(0,Math.min(innerHeight-height,event.clientY-drag.y))}px`;
  });
  handle.addEventListener('lostpointercapture',()=>{drag=undefined;});

  const tidy=text=>text.trim().replace(/\s+/g,' ');
  const rendered=node=>node.getClientRects().length>0 && getComputedStyle(node).visibility==='visible';
  const avatarButtons=(game,kind)=>[...new Set([...game.querySelectorAll('img[alt]')]
    .filter(image=>image.alt.toLowerCase()===kind)
    .map(image=>image.closest('button,[role="button"]')).filter(button=>button && rendered(button)))];

  function readSeat(button) {
    let name=null;
    for (let row=button.parentElement,depth=0;row && depth<5;row=row.parentElement,depth++) {
      const rows=row.innerText.split('\n').map(tidy).filter(Boolean);
      const names=rows.filter(text=>!/^\d+$/.test(text));
      if (names.length>1) break;
      if (names.length!==1 || names[0].length>40) continue;
      name=names[0];
      const stats=rows.filter(text=>/^\d+$/.test(text)).map(Number);
      if (stats.length===5) return {name,points:stats[0],resourceCount:stats[1],developmentCount:stats[2],
        playedKnights:stats[3],roadLength:stats[4]};
    }
    return {name};
  }

  const eventPatterns=[
    [/^placed (?:a |an )?settlement\b/i,'settlement'],
    [/^(?:placed|built) (?:a |an )?road\b/i,'road'],
    [/^(?:(?:built|placed|upgraded to) (?:a |an )?city|upgraded .* to (?:a )?city)\b/i,'city'],
    [/^rolled\b/i,'roll'],[/^(?:received|got)\b/i,'received'],[/^stole\b/i,'steal'],
    [/^(?:bought|purchased)\b/i,'buy'],[/^discarded\b/i,'discard'],
    [/^moved the robber\b/i,'robber'],[/^played\b/i,'development'],
    [/^(?:traded|exchanged|gave)\b/i,'trade'],[/^(?:offered|wants to give)\b/i,'offer'],[/^passed\b/i,'end'],[/^won\b/i,'win'],
  ];
  const phases=new Map([
    ['Place Settlement','setup_settlement'],['Place Road','setup_road'],['Roll Dice','roll'],
    ['Your Turn','main'],['End Turn','main'],['Answer Trade','answer_trade'],
    ['Move Robber','robber'],['Discard Cards','discard'],
  ]);
  const eventStarts=text=>eventPatterns.some(([pattern])=>pattern.test(text));

  function readLog(game, names) {
    const walker=document.createTreeWalker(game,NodeFilter.SHOW_TEXT);
    const entries=[];
    for (let leaf=walker.nextNode();leaf;leaf=walker.nextNode()) {
      const phrase=tidy(leaf.textContent);
      if (!phrase || phrase.length>300 || !rendered(leaf.parentElement)) continue;
      const direct=names.find(name=>phrase.startsWith(`${name} `) && eventStarts(phrase.slice(name.length+1)));
      if (!direct && !eventStarts(phrase)) continue;
      let player=direct;
      let row=leaf.parentElement;
      for (let depth=0;!player && row!==game && depth<5;depth++,row=row.parentElement) {
        const line=tidy(row.innerText);
        if (line.length>300) break;
        player=names.find(name=>line.startsWith(`${name} `) && eventStarts(line.slice(name.length+1)));
        if (player) break;
      }
      if (!player || !row) continue;
      const text=tidy(row.innerText);
      const action=text.slice(player.length+1);
      const kind=eventPatterns.find(([pattern])=>pattern.test(action))?.[1];
      if (!kind) continue;
      const icons=[...row.querySelectorAll('img[alt]')].map(image=>image.alt)
        .filter(label=>label && label!=='bot' && label!=='Player avatar');
      entries.push({player,kind,text,icons});
    }
    return entries;
  }

  function readRenderedState() {
    const game=document.getElementById('ui-game'), canvas=document.getElementById('game-canvas');
    if (!game || !canvas || !rendered(canvas)) return null;
    const bots=avatarButtons(game,'bot');
    const people=avatarButtons(game,'player avatar');
    if (bots.length!==3 || people.length!==1) return null;
    const seats=[...bots,...people].map(readSeat);
    const names=seats.slice(0,3).map(seat=>seat.name), player=seats[3].name;
    const rows=game.innerText.split('\n').map(tidy);
    return {location:location.href,canvas,phase:rows.map(row=>phases.get(row)).find(Boolean)??null,
      names,player,seats,log:readLog(game,[...names,player].filter(Boolean))};
  }

  function appendLog(previous, current) {
    const key=event=>JSON.stringify(event);
    const old=previous.map(key),fresh=current.map(key);
    for (let overlap=Math.min(old.length,fresh.length);overlap>=0;overlap--) {
      if (fresh.slice(0,overlap).every((entry,i)=>entry===old[old.length-overlap+i])) {
        return {events:[...previous,...current.slice(overlap)].slice(-3000),gap:overlap===0 && old.length>0};
      }
    }
  }

  function mergeBoard(previous,current) {
    if (!previous || previous.tiles.some((tile,index)=>tile.terrain && current.tiles[index].terrain
      && tile.terrain!==current.tiles[index].terrain)) return current;
    const tiles=current.tiles.map((tile,index)=>{
      const cached=previous.tiles[index];
      const useCached=cached.number!==null && (tile.number===null
        || (cached.numberConfidence??0)>(tile.numberConfidence??0));
      return {...tile,terrain:tile.terrain??cached.terrain,number:useCached?cached.number:tile.number,
        numberConfidence:useCached?cached.numberConfidence:tile.numberConfidence};
    });
    const ports=new Map(previous.ports.map(port=>[port.edge,port]));
    for (const port of current.ports) ports.set(port.edge,port);
    return {...current,tiles,ports:[...ports.values()]};
  }

  let running, state, acting=false, lastCapture=0, captures=Promise.resolve();
  function captureFrame() {
    const request=captures.then(async()=>{
      const due=lastCapture+720-Date.now();
      if (due>0) await new Promise(resolve=>setTimeout(resolve,due));
      lastCapture=Date.now();
      const viewport={width:innerWidth,height:innerHeight};
      const response=await chrome.runtime.sendMessage({type:'colonist-board-frame'});
      if (response?.error) throw new Error(response.error);
      if (!response?.frame) throw new Error('Chrome did not return the visible board.');
      return {frame:response.frame,viewport};
    });
    captures=request.catch(()=>{});
    return request;
  }
  async function controlFrame() {
    const snapshot=await captureFrame();
    const image=await createImageBitmap(await (await fetch(snapshot.frame)).blob());
    const canvas=new OffscreenCanvas(image.width,image.height);
    const context=canvas.getContext('2d');
    context.drawImage(image,0,0);
    image.close();
    const {data,width,height}=context.getImageData(0,0,canvas.width,canvas.height);
    const pixel=(x,y)=>{
      const px=Math.round(x*width/snapshot.viewport.width),py=Math.round(y*height/snapshot.viewport.height);
      if (px<0 || py<0 || px>=width || py>=height) return [0,0,0];
      const offset=4*(py*width+px);
      return [data[offset],data[offset+1],data[offset+2]];
    };
    return {...snapshot,pixel};
  }
  const execute=globalThis.catanBotColonistControls.create({read:readRenderedState,capture:controlFrame});
  globalThis.catanBotColonistReader={snapshot:()=>state?structuredClone(state):null};
  function stop(message) {
    running=undefined;
    button.textContent='Read match';
    status.textContent=message;
  }
  function showState() {
    const {board,events,phase,names,player,seats}=state;
    const terrain=board?.tiles.filter(tile=>tile.terrain).length??0;
    const numbered=board?.tiles.filter(tile=>tile.number>0).length??0;
    const scan=state.boardFresh?'':' · board pending';
    status.textContent=`${terrain}/19 terrain · ${numbered}/18 numbers · ${events.length} events${scan}`;
    details.hidden=false;
    if (!details.open) return;
    const view=[`Seat ${player??'unread'} · ${phase??'phase unread'}`,`Bots ${names.map(name=>name??'unread').join(', ')}`];
    const scores=seats.filter(seat=>seat.name && Number.isInteger(seat.points));
    if (scores.length) view.push(scores.map(seat=>`${seat.name} ${seat.points} VP / ${seat.resourceCount} cards`).join(' · '));
    if (board) {
      view.push(`Board fit ${board.matchedBadges} token positions`);
      const tiles=[...board.tiles].sort((a,b)=>Math.abs(a.y-b.y)<4?a.x-b.x:a.y-b.y);
      view.push(tiles.map(tile=>`${tile.terrain??'?'} ${tile.number??'?'}`).join(' · '));
      view.push(`Piece candidates ${board.vertices.filter(vertex=>vertex.pieceColor).length} · Road candidates ${board.edges.filter(edge=>edge.roadColor).length}`);
      view.push(`Port candidates ${board.ports.length}/9 · ${board.ports.map(port=>`${port.terrain} ${port.ratio}:1`).join(' · ')}`);
    }
    if (state.gap) view.push('The action log has an unread interval.');
    view.push(...events.slice(-7).map(event=>event.text));
    output.textContent=view.join('\n\n');
  }
  details.addEventListener('toggle',()=>{if (state && running) showState();});

  async function observe(session) {
    try {
      while (running===session) {
        const renderedState=readRenderedState();
        if (!renderedState) return stop('Open a four-player Bots match to read it.');
        if (state && state.location!==renderedState.location) {
          state=undefined;
          details.hidden=true;
          output.textContent='';
          return stop('Match changed. Press Read match to start a new scan.');
        }
        const {location:match,phase,names,player,seats,log,canvas}=renderedState;
        const {events,gap}=appendLog(state?.events??[],log);
        state={location:match,phase,names,player,seats,events,gap:Boolean(state?.gap || gap),board:state?.board};
        if (!document.hidden && !acting) {
          const rect=canvas.getBoundingClientRect();
          const {frame,viewport}=await captureFrame();
          if (running!==session) return;
          const board=await globalThis.catanBotColonistBoard.readFrame(frame,viewport,rect);
          if (running!==session) return;
          if (board) state.board=mergeBoard(state.board,board);
          state.boardFresh=Boolean(board);
          showState();
        }
        await new Promise(resolve=>setTimeout(resolve,950));
      }
    } catch (error) {
      if (running===session) stop(error.message);
    }
  }

  button.addEventListener('click',()=>{
    if (running) return stop('Stopped. The last observation remains in memory.');
    if (state?.location!==location.href) state=undefined;
    running={};
    button.textContent='Stop';
    status.textContent='Reading the visible board and action log…';
    observe(running);
  });
  addEventListener('hashchange',()=>{
    if (state?.location===location.href) return;
    state=undefined;
    details.hidden=true;
    output.textContent='';
    stop('Start a four-player Bots match.');
  });

  const form=shadow.querySelector('form');
  const select=form.elements.namedItem('action');
  const result=form.querySelector('[data-result]');
  const actionButton=form.querySelector('button');
  const resources=['wood','brick','sheep','wheat','ore'];
  const tradeActions=['offer','bank'];
  const boardActions=['road','settlement','city'];
  select.addEventListener('change',()=>{
    for (const label of form.querySelectorAll('[data-trade]')) label.hidden=!tradeActions.includes(select.value);
    form.querySelector('[data-target]').hidden=!boardActions.includes(select.value);
  });
  function bundle(text) {
    const counts=resources.map(()=>0);
    for (const item of text.trim().split(/\s*,\s*/)) {
      const match=/^(wood|brick|sheep|wheat|ore)\s*:\s*(\d+)$/.exec(item.trim().toLowerCase());
      if (!match) throw new Error('Enter resources and counts, for example ore:1, sheep:2.');
      counts[resources.indexOf(match[1])]+=Number(match[2]);
    }
    return counts;
  }
  form.addEventListener('submit',async event=>{
    event.preventDefault();
    if (acting) return;
    acting=true;
    actionButton.disabled=true;
    result.textContent='Checking the game…';
    try {
      const values=new FormData(form);
      const kind=values.get('action');
      const action={kind};
      if (tradeActions.includes(kind)) {
        action.give=bundle(values.get('give'));
        action.take=bundle(values.get('take'));
      }
      if (boardActions.includes(kind)) {
        const target=values.get('target');
        if (!target) throw new Error('Enter the edge or vertex ID.');
        action.target=Number(target);
      }
      result.textContent=await execute(action);
    } catch (error) {
      result.textContent=error.message;
    } finally {
      acting=false;
      actionButton.disabled=false;
    }
  });
})();
