const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');

const source = readFileSync(join(__dirname,'../../chrome-advisor/colonist-controls.js'),'utf8');

function fixture(phase,{piece}={}) {
  const calls=[];
  const bounds=(left,top,width=60,height=60)=>({left,top,right:left+width,bottom:top+height,width,height});
  const buttons={trade:bounds(380,620),pass:bounds(720,620),city:bounds(652,620),
    'trade-bank':bounds(380,485),'trade-players':bounds(380,551)};
  const state={player:'QA',names:['A','B','C'],location:'https://colonist.io/#practice',
    phase,log:phase==='answer_trade'?[{player:'B',kind:'offer'}]:[]};
  const log=kind=>state.log.push({player:'QA',kind});
  let composer=false,selected=false;
  const canvas={closest:()=>null,getBoundingClientRect:()=>bounds(0,0,800,700),dispatchEvent(event){
    if(event.type!=='pointerup')return;
    calls.push('canvas');
    if(state.phase==='roll'){state.phase='main';log('roll');}
    else if(selected)log(piece);
    else selected=true;
  }};
  state.canvas=canvas;
  const target={closest:()=>null,dispatchEvent({clientX:x,clientY:y}){
    const inBox=box=>x>=box.left&&x<=box.right&&y>=box.top&&y<=box.bottom;
    if(inBox(buttons.trade)){composer=true;calls.push('composer');}
    else if(inBox(buttons['trade-players'])){calls.push('offer');log('offer');}
    else if(inBox(buttons['trade-bank'])){calls.push('bank');log('trade');}
    else if(state.phase==='answer_trade'){calls.push(x>740?'accept':'reject');state.phase=null;}
    else if(y>=620&&x>490)calls.push('build mode');
    else calls.push(y<550?'receive':'give');
  }};
  const game={contains:node=>node===target || node===canvas || Boolean(node.getBoundingClientRect)};
  const document={getElementById(id){
    if(id==='ui-game')return game;
    const key=id.replace('action-button-','').replace('build-city','city').replace('pass-turn','pass');
    if(!buttons[key] || (key.startsWith('trade-')&&!composer))return null;
    return {getBoundingClientRect:()=>buttons[key]};
  },elementFromPoint(x,y){return phase==='roll'||(piece&&y<590)?canvas:target;}};
  class Event {constructor(type,opts){Object.assign(this,{type},opts);}}
  const context={document,window:{},setTimeout,performance,getComputedStyle:()=>({visibility:'visible'}),
    MouseEvent:Event,PointerEvent:Event,catanBotColonistBoard:{async readFrame(){return {matchedBadges:18,
      vertices:[{x:300,y:300},{x:350,y:300}],edges:[{a:0,b:1}]};}}};
  vm.runInNewContext(source,context);
  const capture=async()=>({frame:'fixture',viewport:{},pixel(x,y){
    const blue=[72,166,206],dark=[30,30,30];
    if(phase==='roll')return [220,227,234];
    if(phase==='answer_trade')return blue;
    if(piece)return selected?blue:dark;
    if(y>590)return x<46?[133,201,193]:dark;
    return x<46?[29,157,50]:dark;
  }});
  return {run:context.catanBotColonistControls.create({read:()=>({...state,log:state.log.slice()}),capture}),calls,state};
}

(async()=>{
  assert.equal(await fixture('roll').run({kind:'roll'}),'Dice rolled.');
  for(const kind of ['accept','reject']){
    const {run,calls}=fixture('answer_trade');
    assert.match(await run({kind}),/Trade (accepted|declined)/);
    assert.deepEqual(calls,[kind]);
  }
  assert.match(await fixture('main').run({kind:'open_trade'}),/opened/);
  for(const [kind,quantity] of [['offer',1],['bank',2]]){
    const {run,calls}=fixture('main');
    assert.match(await run({kind,give:[0,0,0,0,quantity],take:[1,0,0,0,0]}),/sent|completed/);
    assert.deepEqual(calls,['composer',...Array(quantity).fill('give'),'receive',kind]);
  }
  for(const kind of ['road','settlement','city']){
    const {run,calls,state}=fixture('main',{piece:kind});
    state.log.push({player:'QA',kind});
    assert.match(await run({kind,target:0}),/placed/);
    assert.deepEqual(calls,['build mode','canvas','canvas']);
  }
  const beforeRoll=fixture('roll');
  await assert.rejects(()=>beforeRoll.run({kind:'offer'}),/after rolling/);
  assert.equal(beforeRoll.calls.length,0);
  console.log('Colonist control fixtures passed.');
})().catch(error=>{console.error(error);process.exitCode=1;});
