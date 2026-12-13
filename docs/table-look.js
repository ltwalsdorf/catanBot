// Original artwork for the catanBot table. No external images or icon fonts.
const resourceNames = {
  wood:'Lumber', brick:'Brick', sheep:'Wool', wheat:'Grain', ore:'Ore',
};
const developmentNames = {
  knight:'Knight', roads:'Road Building', plenty:'Year of Plenty',
  monopoly:'Monopoly', point:'Victory Point', development:'Development',
};
const aliases = new Map(Object.entries({
  lumber:'wood', forest:'wood', hill:'brick', hills:'brick', wool:'sheep',
  pasture:'sheep', grain:'wheat', fields:'wheat', field:'wheat', mountain:'ore', mountains:'ore',
  road_building:'roads', year_of_plenty:'plenty', victory_point:'point',
  victory_points:'point', vp:'point', dev:'development', buy:'development',
  development_card:'development', buy_development_card:'development',
  build_road:'road', build_settlement:'settlement', upgrade_city:'city', build_city:'city',
  roll:'dice', roll_dice:'dice', end:'check', end_turn:'check', pass:'check',
  accept:'check', confirm:'check', reject:'close', cancel:'close',
  offer:'trade', counter:'trade', counteroffer:'trade', purchase:'development', bank_trade:'bank',
}));
const normalized = n => String(n??'').trim().toLowerCase().replace(/[^a-z0-9]+/g,'_').replace(/^_+|_+$/g,'');
const resolve = n => aliases.get(normalized(n)) ?? normalized(n);
const H = v => String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const line = (d, n=2.25) => '<path d="'+d+'" fill="none" stroke="currentColor" stroke-width="'+n+'" stroke-linecap="round" stroke-linejoin="round"/>';
const shape = (d, light) => '<path d="'+d+'" fill="'+(light?'var(--ct-detail)':'currentColor')+'"/>';
const dot = (x,y,r=1.7) => '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="currentColor"/>';
const glyphs = Object.freeze({
  wood: shape('M7 21l14-12 8 3v6l-14 13-8-3zm12 10 13-11 7 3v6L25 41l-6-3z')+
    '<path d="M8 21l7 3v7m-7-10 13-11m-5 14 12-11M21 31l5 3v6m0-6 12-10" fill="none" stroke="var(--ct-detail)" stroke-width="1.5" stroke-linejoin="round"/>'+
    '<path d="M10 24l3 2m9 8 2 2" stroke="var(--ct-detail)" stroke-width="1.2" stroke-linecap="round"/>',
  brick: shape('M8 13h14v8H8zm17 0h15v8H25zM5 24h10v7H5zm13 0h13v7H18zm16 0h9v7h-9zM8 34h14v6H8zm17 0h15v6H25z')+
    '<path d="M11 16h7m10 0h8M8 27h4m9 0h6m9 0h4m-29 9h7m10 0h8" stroke="var(--ct-detail)" stroke-width="1.3" opacity=".68" stroke-linecap="round"/>',
  sheep: shape('M11 30q-5-2-5-8 0-4 4-6 1-6 7-6 4-4 10-1 7-2 10 4l4 4v7q-1 4-6 4-3 5-8 5H15q-3 0-4-3z')+
    shape('M32 15q8-3 10 4v5q-3 3-8-1z',true)+line('M13 31v6m12-5v5')+
    '<circle cx="37" cy="19" r="1.35" fill="currentColor"/><path d="M14 17q0-3 3-3m2 10q1-3 4-2m2-9q4-1 5 3m-3 12q4 1 5-2" stroke="var(--ct-detail)" stroke-width="1.5" stroke-linecap="round" fill="none"/>',
  wheat: line('M24 41V11m0 27q-7 0-11-6m11-1q7-1 11-6m-11 0q-8-1-13-9m13 2q8-2 10-9',2)+
    shape('M22 15q-8-2-10-9 8 2 10 9zm5-1q3-8 9-8 0 7-9 8zm-5 9q-10-1-14-8 10 0 14 8zm5-2q5-7 12-6-2 7-12 6zm-5 8Q10 29 8 22q10 0 14 7zm5 1q4-6 13-6-2 6-13 6zm-5 5q-8 0-11-5 7-1 11 5zm5 2q3-5 11-6-3 5-11 6z'),
  ore: shape('M4 33l10-16 8 6 9-12 13 23-7 6H12z')+
    shape('M14 18l3 10-6-2-3 4zm17-5 8 15-8-5-4 4-5-2z',true)+
    '<path d="M8 31l9-2 5 6 9-9 8 3" stroke="var(--ct-detail)" stroke-width="1.5" fill="none" stroke-linecap="round"/>',
  knight: shape('M13 19l7-10 12-2 8 10v14l-6 6H18l-5-6zm8-4-3 9 13 3 6-4v-7l-6-5z')+
    line('M9 40h31m-26-6-4 5m25-6 4 5')+'<path d="M19 25l10 3 8-4m-11 4v6m4-5v4m4-6v5" fill="none" stroke="var(--ct-detail)" stroke-width="1.4"/>',
  roads: line('M8 40l11-14-5-10 3-9m20 33-9-15 7-9-4-9',3)+
    '<path d="M24 39l-1-4m0-5 1-4m0-5 2-4m0-4-1-4" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
  plenty: shape('M25 16q4-9 13-9-1 8-9 12m-7 1Q12 17 11 9q9 1 13 8M5 25h38l-5 14H10z')+
    line('M6 24h36m-27-1q2-7 8-7m5 7q3-7 7-5')+
    '<path d="M13 29h22m-20 5h18" stroke="var(--ct-detail)" stroke-width="1.65" stroke-linecap="round"/>',
  monopoly: shape('M20 7h9l2 9 7-4 3 7-5 5v10H12V24l-5-5 3-7 7 4zM12 37h24v4H12z')+
    '<path d="M18 29l6-8 6 8z" fill="var(--ct-detail)"/>',
  point: shape('M24 5l5.9 12 13.2 2-9.6 9.4 2.2 13.2L24 35.4l-11.7 6.2 2.2-13.2L5 19l13.2-2z')+
    '<path d="M24 14v14m-5 3h10" fill="none" stroke="var(--ct-detail)" stroke-linecap="round" stroke-width="2"/>',
  development: line('M17 8h17q3 0 3 3v27q0 3-3 3H17q-3 0-3-3V11q0-3 3-3zM10 36q-3 0-3-3V10q0-4 4-4')+
    shape('M25 13l3 9 8 3-8 3-3 9-3-9-8-3 8-3z'),
  road: line('M7 37l28-21m-19 27 27-21',4)+line('M13 39l4-3m4-3 4-3m4-3 4-3m4-3 4-3',1.35),
  settlement: shape('M6 23L24 8l18 15v17H6z')+shape('M21 26h7v14h-7z',true)+line('M3 24L24 7l21 17'),
  city: shape('M4 39V23h7V15h10v6h5V10h10v13h8v16z')+
    shape('M9 28h5v5H9zm10 0h5v5h-5zm10 0h5v5h-5zm10 0h3v5h-3z',true),
  dice: '<rect x="9" y="9" width="30" height="30" rx="7" fill="none" stroke="currentColor" stroke-width="3"/>'+
    [ [17,17],[31,17],[24,24],[17,31],[31,31] ].map(p=>dot(...p,2.5)).join(''),
  trade: line('M8 17h31m-8-8 8 8-8 8M40 31H9m8 8-8-8 8-8',3.5),
  bank: shape('M4 17L24 7l20 10v4H4zm5 8h5v10H9zm11 0h8v10h-8zm14 0h5v10h-5zM5 38h38v4H5z'),
  robber: dot(24,12,5)+shape('M24 19q7 0 9 10l3 10H12l3-10q2-10 9-10z'),
  discard: line('M10 13h28m-24 0 2 26h16l2-26m-15 0V8h10v5m-9 7v12m8-12v12',2.8),
  check: line('M9 25l10 9 20-20',5),
  close: line('M13 13l22 22m0-22L13 35',4),
  lock: line('M14 21V14a10 10 0 0 1 20 0v7m-23 0h26v19H11z')+dot(24,30,3),
  anchor: line('M24 15v25m-7-15h14M6 29q3 11 18 11t18-11M6 29l6 3m30-3-6 3',2.8)+
    '<circle cx="24" cy="11" r="4" fill="none" stroke="currentColor" stroke-width="2.5"/>',
  ship: shape('M7 31h34l-7 10H14zM23 6v21H9zm4 1 12 20H27z'),
  desert: shape('M4 34l13-14 12 13 7-8 8 9v4H4z')+dot(31,13,4)+line('M8 42h32',1.5),
  generic: shape('M24 6l4.6 13.4L42 24l-13.4 4.6L24 42l-4.6-13.4L6 24l13.4-4.6z'),
});
const players = Object.freeze([
  Object.freeze({name:'Harbor Blue',color:'#69adff',ink:'#081f3d',stroke:'#102e60',glow:'#69adff42'}),
  Object.freeze({name:'Signal Red',color:'#ff777d',ink:'#370a12',stroke:'#5e1627',glow:'#ff777d42'}),
  Object.freeze({name:'Copper Orange',color:'#ffc06e',ink:'#382000',stroke:'#69400b',glow:'#ffc06e42'}),
  Object.freeze({name:'Sail Ivory',color:'#f0efe1',ink:'#202820',stroke:'#48514c',glow:'#f0efe142'}),
]);
export const SEAT_PALETTE = players;
export const seatColor = seat => players[seat]?.color ?? '#a7b6bc';
export const seatName = seat => players[seat]?.name ?? 'Unassigned';
export const seatStyle = seat => {
  const s = players[seat] ?? {color:'#a7b6bc',ink:'#18272e',stroke:'#3e585f',glow:'#a7b6bc42'};
  return '--seat:'+s.color+';--seat-ink:'+s.ink+';--seat-stroke:'+s.stroke+';--seat-glow:'+s.glow;
};

const resourceArt = new Set(["wood","brick","sheep","wheat","ore","desert","port"]);
export function tableIcon(name, {size=24, x, y, label, className=''}={}) {
  const k=resolve(name);
  const n=Number.isFinite(Number(size))?Math.max(0,Math.min(Number(size),4096)):24;
  const xy = ['x','y'].map((key,i)=>{
    const v = [x,y][i]; return v == null || !Number.isFinite(Number(v)) ? '' : ' '+key+'="'+Number(v)+'"';
  }).join('');
  const classes='ct-icon ct-icon--'+(resourceArt.has(k)||Object.hasOwn(glyphs,k)?k:'generic')+(className?' '+className:'');
  return '<svg class="'+H(classes)+'" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" width="'+n+'" height="'+n+'"'+xy+
    (label?' role="img" aria-label="'+H(label)+'"':' aria-hidden="true"')+' focusable="false">'+
    (resourceArt.has(k)?'<use href="./resource-icons.svg#'+k+'" width="48" height="48"/>' : Object.hasOwn(glyphs,k)?glyphs[k]:glyphs.generic)+'</svg>';
}
function card(kind, key, {count, label, locked=false, compact=false}={}) {
  const family=kind==='resource'?resourceNames:developmentNames;
  const fallback=kind==='resource'?'generic':'development';
  const resolved=resolve(key);
  const k=Object.hasOwn(family,resolved)?resolved:fallback;
  const name=label??family[k]??'Resource';
  const quantity=count == null ? null : Math.max(0,Math.trunc(Number(count)||0));
  const accessible=[name,quantity==null?'':String(quantity),locked?'not playable this turn':''].filter(Boolean).join(', ');
  return '<span class="ct-card ct-card--'+kind+' ct-card--'+k+(quantity===0?' ct-card--empty':'')+(compact?' ct-card--compact':'')+'" role="img" aria-label="'+H(accessible)+'" title="'+H(accessible)+'">'+
    '<span class="ct-card-art">'+tableIcon(k,{size:42})+'</span>'+
    '<span class="ct-card-label" aria-hidden="true">'+H(name)+'</span>'+
    (quantity!=null?'<span class="ct-card-count" aria-hidden="true">'+H(quantity)+'</span>':'')+
    (locked?'<span class="ct-card-lock">'+tableIcon('lock',{size:12})+'</span>':'')+'</span>';
}
export const resourceCard = (name,opts) => card('resource',name,opts);
export const developmentCard = (name,opts) => card('development',name,opts);
