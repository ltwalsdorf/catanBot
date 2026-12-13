(() => {
  if (globalThis.catanBotColonistControls) return;

  const resources=['wood','brick','sheep','wheat','ore'];
  const ids={trade:'action-button-trade',players:'action-button-trade-players',
    bank:'action-button-trade-bank',city:'action-button-build-city',pass:'action-button-pass-turn'};
  const pause=ms=>new Promise(resolve=>setTimeout(resolve,ms));
  const center=rect=>({x:(rect.left+rect.right)/2,y:(rect.top+rect.bottom)/2});
  const token=event=>event?JSON.stringify(event):'';

  function elementRect(key) {
    const element=document.getElementById(ids[key]);
    if (!element || !document.getElementById('ui-game')?.contains(element)) return null;
    const bounds=element.getBoundingClientRect();
    return bounds.width>0 && bounds.height>0 && getComputedStyle(element).visibility==='visible'?bounds:null;
  }

  function tap(point, canvas) {
    const {x,y}=point;
    const target=document.elementFromPoint(x,y);
    if (!target || (target!==canvas && !document.getElementById('ui-game')?.contains(target))) {
      throw new Error('The selected game control is covered or outside the visible board.');
    }
    if (target.closest('[disabled],[aria-disabled="true"]')) throw new Error('The game control is disabled.');
    const options={view:window,clientX:x,clientY:y,button:0,bubbles:true,cancelable:true,composed:true};
    if (target===canvas) {
      const pointer={...options,pointerId:1,pointerType:'mouse',isPrimary:true};
      target.dispatchEvent(new PointerEvent('pointermove',pointer));
      target.dispatchEvent(new PointerEvent('pointerdown',{...pointer,buttons:1}));
      target.dispatchEvent(new PointerEvent('pointerup',pointer));
    } else {
      target.dispatchEvent(new MouseEvent('click',options));
    }
  }

  function resourceColor([r,g,b]) {
    if (r<117 && g>105 && b<105 && g>1.36*r) return 'wood';
    if (r>120 && r>1.37*g && r>1.36*b) return 'brick';
    if (g>143 && r>105 && g>r*1.03 && b<120) return 'sheep';
    if (r>175 && g>120 && r>1.08*g && g>1.45*b) return 'wheat';
    if (g>146 && b>140 && g>r*1.14 && Math.abs(g-b)<53) return 'ore';
    return null;
  }

  function visibleCards(screen, rect, toolbar, receive) {
    const width=toolbar.width,height=toolbar.height;
    const start=rect.left+width*0.42;
    const y=receive?elementRect('bank')?.top-height*0.47:toolbar.top+height*0.46;
    if (!Number.isFinite(y)) return [];
    const found=[];
    for (let i=0;i<5;i++) {
      const x=start+i*width*0.56;
      const colors=[-0.15,0,0.15].flatMap(dy=>[-0.16,-0.09,0.09,0.16]
        .map(dx=>resourceColor(screen.pixel(x+dx*width,y+dy*height))));
      const kind=resources.find(resource=>colors.filter(color=>color===resource).length>=5);
      if (kind) found.push({kind,x,y});
    }
    return found;
  }

  function tradeBundles(action) {
    const valid=bundle=>Array.isArray(bundle) && bundle.length===resources.length
      && bundle.every(amount=>Number.isInteger(amount) && amount>=0 && amount<=19);
    const {give,take}=action;
    if (!valid(give) || !valid(take) || !give.some(Boolean) || !take.some(Boolean)
      || give.some((count,i)=>count>0 && take[i]>0)) throw new Error('Choose different resources to give and receive.');
    if (action.kind==='bank' && (give.filter(Boolean).length!==1 || ![2,3,4].includes(give.find(Boolean))
      || take.filter(Boolean).length!==1 || take.find(Boolean)!==1)) {
      throw new Error('A bank or port trade gives two, three, or four matching cards for one different card.');
    }
    return [give,take];
  }

  function isBlueControl(color) {
    const [r,g,b]=color;
    return b>144 && g>103 && g>r*1.18 && b>r*1.35;
  }

  function confirmedPlacement(screen, point, edgeLength) {
    for (const distance of [0.79,0.87,0.95]) {
      const y=point.y-edgeLength*distance;
      const votes=[-0.31,-0.25,0.25,0.31].filter(dx=>isBlueControl(screen.pixel(point.x+edgeLength*dx,y)));
      if (votes.length>=3) return {x:point.x,y};
    }
    return null;
  }

  function create({read, capture}) {
    let busy=false;

    return async function execute(action) {
      if (busy) throw new Error('Wait for the current action to finish.');
      const start=read();
      if (!start?.player || start.names.some(name=>!name)) throw new Error('Open a four-player Bots match first.');
      busy=true;
      const game=()=>{
        if (document.hidden) throw new Error('Keep the Bots match tab visible.');
        const live=read();
        if (!live || live.location!==start.location || live.player!==start.player
          || live.names.some((name,index)=>name!==start.names[index])) throw new Error('The practice match changed.');
        return live;
      };
      const click=point=>tap(point,game().canvas);
      const rect=key=>{
        const control=elementRect(key);
        if (!control) throw new Error(`The ${key} control is not visible.`);
        return control;
      };
      const after=async (predicate,description,timeout=3500)=>{
        const deadline=performance.now()+timeout;
        do {
          const live=game();
          if (predicate(live)) return live;
          await pause(90);
        } while (performance.now()<deadline);
        throw new Error(`Colonist did not confirm ${description}. Check the game before retrying.`);
      };
      const oldLog=start.log.map(token);
      const newEvent=(live,kinds)=>{
        const events=live.log.map(token);
        for (let overlap=Math.min(oldLog.length,events.length);overlap>=(oldLog.length?1:0);overlap--) {
          if (!events.slice(0,overlap).every((entry,i)=>entry===oldLog[oldLog.length-overlap+i])) continue;
          return live.log.slice(overlap).some(event=>event.player===start.player && kinds.includes(event.kind));
        }
        return false;
      };

      try {
        const toolbar=rect('pass');
        if (action.kind==='roll') {
          if (start.phase!=='roll') throw new Error('Wait for your Roll Dice prompt.');
          const dice={x:toolbar.right-toolbar.width*1.81,y:toolbar.top-toolbar.height*1.38};
          const screen=await capture();
          const light=[-0.3,0.3].every(dx=>screen.pixel(dice.x+dx*toolbar.width,dice.y).every(channel=>channel>145));
          if (!light || game().phase!=='roll') throw new Error('The roll control could not be matched on screen.');
          click(dice);
          await after(live=>live.phase!=='roll' && newEvent(live,['roll']),'the dice roll');
          return 'Dice rolled.';
        }

        if (['accept','reject'].includes(action.kind)) {
          const incoming=start.log.findLast(event=>['offer','trade','bank'].includes(event.kind));
          if (start.phase!=='answer_trade' || incoming?.kind!=='offer' || incoming.player===start.player) {
            throw new Error('There is no identifiable incoming offer.');
          }
          const bounds=start.canvas.getBoundingClientRect();
          const point={x:toolbar.right-toolbar.width*(action.kind==='accept'?0.35:0.96),
            y:bounds.top+toolbar.height*1.96};
          const screen=await capture();
          const activeOffer=game().log.findLast(event=>['offer','trade','bank'].includes(event.kind));
          const colored=[-0.2,0.2].some(x=>isBlueControl(screen.pixel(point.x+x*toolbar.width,point.y)));
          if (!colored || game().phase!=='answer_trade' || token(activeOffer)!==token(incoming)) {
            throw new Error('The incoming offer or its response button changed.');
          }
          click(point);
          await after(live=>live.phase!=='answer_trade' || newEvent(live,['trade']),`the ${action.kind} response`);
          return action.kind==='accept'?'Trade accepted.':'Trade declined.';
        }

        if (['open_trade','offer','bank'].includes(action.kind)) {
          if (start.phase!=='main') throw new Error('Trade during your turn after rolling.');
          const bundles=action.kind==='open_trade'?null:tradeBundles(action);
          if (!elementRect('players')) {
            click(center(rect('trade')));
            await after(()=>Boolean(elementRect('players') && elementRect('bank')),'the trade composer');
          } else if (bundles) {
            throw new Error('Close the existing trade composer before submitting a new bundle.');
          }
          if (!bundles) return 'Trade composer opened.';

          for (const [side,bundle] of bundles.entries()) {
            for (const [index,count] of bundle.entries()) {
              for (let i=0;i<count;i++) {
                if (game().phase!=='main') throw new Error('The turn changed while composing the trade.');
                const screen=await capture();
                const choices=visibleCards(screen,game().canvas.getBoundingClientRect(),rect('trade'),side===1);
                const card=choices.find(choice=>choice.kind===resources[index]);
                if (!card) throw new Error(`Could not identify the ${resources[index]} card in the trade composer.`);
                click(card);
              }
            }
          }
          if (game().phase!=='main') throw new Error('The turn changed before the trade could be submitted.');
          click(center(rect(action.kind==='bank'?'bank':'players')));
          await after(live=>newEvent(live,action.kind==='bank'?['trade','bank']:['offer']), 'the trade');
          return action.kind==='bank'?'Bank or port trade completed.':'Player offer sent. Confirm a responding player in Colonist.';
        }

        if (!['road','settlement','city'].includes(action.kind)) throw new Error('This action is not supported.');
        const setup=start.phase===`setup_${action.kind}`;
        if (!setup && start.phase!=='main') throw new Error('Wait for your own build prompt or turn.');
        if (!Number.isInteger(action.target) || action.target<0) throw new Error('Choose a simulator edge or vertex ID.');
        const screen=await capture();
        const board=await globalThis.catanBotColonistBoard.readFrame(screen.frame,screen.viewport,start.canvas.getBoundingClientRect());
        if (!board || board.matchedBadges<15) throw new Error('The board geometry could not be read for this placement.');
        const {vertices,edges}=board;
        const edge=action.kind==='road'?edges[action.target]:null;
        const target=action.kind==='road'?(edge && {x:(vertices[edge.a].x+vertices[edge.b].x)/2,
          y:(vertices[edge.a].y+vertices[edge.b].y)/2}):vertices[action.target];
        if (!target) throw new Error('That edge or vertex ID does not exist on the board.');
        const reference=edges[0];
        const length=Math.hypot(vertices[reference.a].x-vertices[reference.b].x,vertices[reference.a].y-vertices[reference.b].y);
        if (confirmedPlacement(screen,target,length)) throw new Error('Close the existing board selection before building.');
        if (!setup) {
          const city=rect('city');
          const offset={road:2,settlement:1,city:0}[action.kind];
          const position=center(city);
          click({x:position.x-offset*(center(toolbar).x-position.x),y:position.y});
        }
        click(target);
        const confirm=confirmedPlacement(await capture(),target,length);
        if (!confirm) throw new Error('Colonist did not show a confirmation at that location.');
        if (game().phase!==start.phase) throw new Error('The turn changed before confirmation.');
        click(confirm);
        await after(live=>newEvent(live,[action.kind]),`the ${action.kind} placement`);
        return `${action.kind[0].toUpperCase()+action.kind.slice(1)} placed.`;
      } finally {
        busy=false;
      }
    };
  }

  globalThis.catanBotColonistControls={create};
})();
