/* Run against local ./docs via HTTP. PLAYWRIGHT_MODULE and CHROMIUM may override the installed defaults. */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const cp=require('node:child_process');
const path=require('node:path');
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const fixture=JSON.parse(cp.execFileSync('python',[path.join(__dirname,'trade_fixture.py')],{encoding:'utf-8'}));
const base=process.env.PLAY_BASE||'http://127.0.0.1:8139';
const css=['app.css','play.css','table-look.css','table-controls.css'];
const html=(scenario)=>`<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1"><section id="play"></section>${css.map(x=>'<link rel=stylesheet href="/'+x+'">').join('')}
<script type="module">import {mountPlay} from "/play.js";
const f=${JSON.stringify(fixture)}; const scenario=${JSON.stringify(scenario)};
let current=f[scenario];
window.moves=[];
const demo=mountPlay(document.querySelector('#play'),{
 catalog:async()=>['a','b','c'].map(x=>({id:x,name:x.toUpperCase(),available:true})),
 start:async()=>current,
 act:async(action)=>{
   moves.push(action);
   const key=typeof action==='string'?'bank':scenario==='counter'?'counterAct':'player';
   const target=f[key];
   if(typeof action==='string' ? target.id!==action : target.id!==action.id || JSON.stringify(target.args)!==JSON.stringify(action.args))throw Error('Invalid fixture action '+JSON.stringify(action));
   return current=target.result;
 }
}); demo.activate();
</script>`;
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM||'/usr/bin/chromium',args:['--no-sandbox','--disable-dev-shm-usage']});
 async function pageFor(w,scenario){
   const context=await browser.newContext({viewport:{width:w,height:840},hasTouch:w<600,isMobile:w<600,serviceWorkers:'block'});
   const page=await context.newPage();const errors=[];
   page.on('pageerror',e=>errors.push(e.message));
   await context.route('**/test-play-trade',r=>r.fulfill({status:200,contentType:'text/html',body:html(scenario)}));
   await page.goto(base+'/test-play-trade');
   await page.getByRole('button',{name:'Start a new game',exact:true}).click();
   await page.locator('.cb-board-svg').waitFor();
   return {page,context,errors};
 }
 try{
   for(const w of [390,1280]){
     const {page,context,errors}=await pageFor(w,'main');
     const numberTokens=await page.locator('.cb-number-marker').evaluateAll(tokens=>tokens.map(t=>{
       const label=t.querySelector('text'),dots=[...t.querySelectorAll('.cb-number-dot')];
       return {number:Number(t.dataset.number),dotCount:dots.length,
         fontPx:label.getBoundingClientRect().height,dotPx:dots[0].getBoundingClientRect().width,
         hot:t.querySelector('.cb-token').classList.contains('cb-hot'),
         separated:label.getBoundingClientRect().bottom<dots[0].getBoundingClientRect().top};
     }));
     assert.equal(numberTokens.length,18);
     for(const t of numberTokens){
       assert.equal(t.dotCount,6-Math.abs(7-t.number));
       assert.equal(t.hot,t.number===6||t.number===8);
       assert.ok(t.fontPx>=12 && t.dotPx>=2 && t.separated,JSON.stringify(t));
     }
     const hand=page.getByRole('button',{name:/Start trade with Lumber/});
     await hand.click();
     const panel=page.locator('#cb-trade-panel');
     assert.equal(await panel.locator('input[type=number]').count(),0);
     assert.equal(await panel.getByRole('button',{name:/^Receive /}).count(),5);
     assert.equal(await panel.getByRole('button',{name:'Remove one Lumber from give'}).count(),1);
     await page.getByRole('button',{name:/^Give Brick/}).click();
     await panel.getByRole('button',{name:'Receive Ore'}).click();
     await panel.getByRole('button',{name:'Receive Ore'}).click();
     assert.equal(await panel.getByRole('button',{name:'Remove one Ore from take'}).locator('.ct-card-count').textContent(),'2');
     await panel.getByRole('button',{name:'Bank / port'}).click();
     assert.match(await panel.innerText(),/Pick a stack/);
     assert.equal(await panel.getByRole('button',{name:'Remove one Brick from give'}).count(),0);
     assert.match(await page.getByRole('button',{name:/^Give Lumber/}).innerText(),/2:1/);
     await panel.getByRole('button',{name:'Players',exact:true}).click();
     assert.equal(await panel.getByRole('button',{name:'Remove one Ore from take'}).locator('.ct-card-count').textContent(),'2');
     const p=await panel.boundingBox(),r=await page.locator('[aria-label="Resource cards"]').boundingBox();
     assert.ok(p.width<=w && (p.y+p.height)<r.y);
     const icon=page.locator('.cb-board-svg .cb-port use').first();
     assert.ok((await icon.getAttribute('href')).startsWith('./resource-icons.svg#'));
     const art=await page.request.get(base+'/resource-icons.svg');
     assert.equal(art.status(),200);
     assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),w);
     if(process.env.PLAY_SCREENSHOTS)await page.screenshot({path:process.env.PLAY_SCREENSHOTS+'/'+w+'-trade.png',fullPage:true});
     await panel.getByRole('button',{name:'Send trade',exact:true}).click();
     await page.waitForFunction(()=>window.moves.length===1);
     assert.deepEqual(await page.evaluate(()=>window.moves[0].args),fixture.player.args);
     assert.deepEqual(errors,[]);
     await context.close();
   }
   {
     const {page,context,errors}=await pageFor(390,'main');
     const port=page.getByRole('button',{name:/Trade using 2:1 Lumber port/});
     await port.focus(); await page.keyboard.press('Enter');
     const panel=page.locator('#cb-trade-panel');
     await panel.getByRole('button',{name:'Add 1 more Lumber'}).click();
     await panel.getByRole('button',{name:'Receive Grain'}).click();
     await panel.getByRole('button',{name:'Receive Ore'}).click();
     assert.equal(await panel.getByRole('button',{name:'Remove one Grain from take'}).count(),0);
     await panel.getByRole('button',{name:'Trade at port'}).click();
     await page.waitForFunction(()=>window.moves.length===1);
     assert.deepEqual(await page.evaluate(()=>window.moves),[fixture.bank.id]);
     await page.getByRole('button',{name:/Start trade with Ore, 2 available/}).waitFor();
     assert.deepEqual(errors,[]);await context.close();
   }
   {
     const {page,context,errors}=await pageFor(390,'counter');
     await page.getByRole('button',{name:/Start trade with Wool/}).click();
     const panel=page.locator('#cb-trade-panel');
     assert.match(await panel.innerText(),/Countering Ada/);
     await panel.getByRole('button',{name:'Receive Ore'}).click();
     await panel.getByRole('button',{name:'Send counteroffer'}).click();
     await page.waitForFunction(()=>window.moves.length===1);
     assert.deepEqual(await page.evaluate(()=>window.moves[0].args),fixture.counterAct.args);
     assert.deepEqual(errors,[]);await context.close();
   }
   {
     const {page,context}=await pageFor(390,'roll');
     assert.equal(await page.getByRole('button',{name:/Start trade with/}).count(),0);await context.close();
   }
   {
     const {page,context}=await pageFor(390,'low');
     await page.getByRole('button',{name:/Start trade with Brick/}).click();
     await page.getByRole('button',{name:'Bank / port'}).click();
     assert.match(await page.locator('#cb-trade-panel').innerText(),/Not enough cards/);
     assert.equal(await page.getByRole('button',{name:'Trade with bank'}).isEnabled(),false);
     assert.match(await page.getByRole('button',{name:/^Give Brick/}).innerText(),/4:1/);
     await context.close();
   }
   console.log('PASS: desktop/mobile hand trade, reversible draft, receive palette, bank options, port execution, counteroffer, and pre-roll guard.');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
