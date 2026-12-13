(() => {
  if (globalThis.catanBotColonistBoard) return;

  const centers = [];
  const corners = [[1,1],[0,2],[-1,1],[-1,-1],[0,-2],[1,-1]];
  for (let q=-2;q<=2;q++) {
    for (let r=-2;r<=2;r++) {
      if (Math.abs(q+r)<=2) centers.push([2*q+r,3*r]);
    }
  }
  const byPoint = (a,b) => a[0]-b[0] || a[1]-b[1];
  const vertices = [...new Map(centers.flatMap(([x,y])=>corners.map(([dx,dy])=>{
    const vertex=[x+dx,y+dy];
    return [vertex.join(','),vertex];
  }))).values()].sort(byPoint);
  const vertexIds = new Map(vertices.map((point,id)=>[point.join(','),id]));
  const neighborCounts = new Map();
  for (const [x,y] of centers) {
    const ring=corners.map(([dx,dy])=>vertexIds.get(`${x+dx},${y+dy}`));
    for (let i=0;i<ring.length;i++) {
      const key=[ring[i],ring[(i+1)%ring.length]].sort((a,b)=>a-b).join(',');
      neighborCounts.set(key,(neighborCounts.get(key)??0)+1);
    }
  }
  const edges = [...neighborCounts.keys()].map(key=>key.split(',').map(Number)).sort(byPoint);

  function lightComponents(image) {
    const {width,height,data}=image;
    const mask=new Uint8Array(width*height);
    for (let i=0,p=0;i<mask.length;i++,p+=4) {
      const r=data[p],g=data[p+1],b=data[p+2];
      mask[i]=Math.min(r,g,b)>186 && Math.max(r,g,b)-Math.min(r,g,b)<55;
    }
    const boxes=[];
    const queue=new Int32Array(mask.length);
    for (let start=0;start<mask.length;start++) {
      if (!mask[start]) continue;
      mask[start]=0;
      let head=0,tail=1;
      queue[0]=start;
      let left=width,right=0,top=height,bottom=0;
      while (head<tail) {
        const p=queue[head++],x=p%width,y=Math.floor(p/width);
        left=Math.min(left,x); right=Math.max(right,x);
        top=Math.min(top,y); bottom=Math.max(bottom,y);
        const neighbors=[];
        if (x>0) neighbors.push(p-1);
        if (x+1<width) neighbors.push(p+1);
        if (y>0) neighbors.push(p-width);
        if (y+1<height) neighbors.push(p+width);
        for (const n of neighbors) {
          if (!mask[n]) continue;
          mask[n]=0;
          queue[tail++]=n;
        }
      }
      const w=right-left+1,h=bottom-top+1;
      if (w>=10 && h>=10 && w<width/8 && h<height/5 && tail/(w*h)>=0.56) {
        boxes.push({left,top,w,h,x:(left+right)/2,y:(top+bottom)/2});
      }
    }
    return boxes;
  }

  function fitBoard(badges) {
    const fits=[];
    for (const a of badges) {
      for (const b of badges) {
        const spacing=b.x-a.x;
        if (spacing<a.w*2.1 || spacing>a.w*3.5 || Math.abs(a.y-b.y)>a.h*0.28) continue;
        const unitX=spacing/2,unitY=spacing/(2*Math.sqrt(3));
        for (const [x,y] of centers) {
          const left=a.x-x*unitX,top=a.y-y*unitY;
          const matches=centers.map(([cx,cy])=>{
            const px=left+cx*unitX,py=top+cy*unitY;
            return badges.find(box=>Math.abs(box.x-px)<unitX*0.26 && Math.abs(box.y-py)<unitY*0.65
              && Math.abs(box.w-a.w)<a.w*0.30);
          });
          const count=matches.filter(Boolean).length;
          if (count<12) continue;
          const error=matches.reduce((sum,box,i)=>box?sum+Math.hypot(box.x-left-centers[i][0]*unitX,box.y-top-centers[i][1]*unitY):sum,0);
          fits.push({left,top,unitX,unitY,matches,count,error});
        }
      }
    }
    return fits.sort((a,b)=>b.count-a.count || a.error-b.error)[0];
  }

  const palette = [
    ['wood',[45,144,64]],['brick',[224,118,57]],['sheep',[157,183,61]],
    ['wheat',[233,186,65]],['ore',[157,166,166]],['desert',[202,184,128]],
  ];
  function pixel(image,x,y) {
    const px=Math.round(x),py=Math.round(y);
    if (px<0 || py<0 || px>=image.width || py>=image.height) return null;
    const p=(py*image.width+px)*4;
    return [image.data[p],image.data[p+1],image.data[p+2]];
  }

  function terrainAt(image,x,y,dx,dy) {
    const votes=new Map(palette.map(([kind])=>[kind,0]));
    for (const row of [-0.45,-0.15,0.15,0.45]) {
      for (const col of [-0.55,-0.42,0.42,0.55]) {
        const color=pixel(image,x+dx*col,y+dy*row);
        if (!color) continue;
        const distances=palette.map(([kind,rgb])=>[kind,Math.hypot(...rgb.map((value,i)=>value-color[i]))]);
        distances.sort((a,b)=>a[1]-b[1]);
        if (distances[0][1]<83) votes.set(distances[0][0],votes.get(distances[0][0])+1);
      }
    }
    const [best,next]=[...votes].sort((a,b)=>b[1]-a[1]);
    return best[1]>=7 && best[1]>=next[1]+3 ? best[0] : null;
  }

  const labels=[2,3,4,5,6,8,9,10,11,12];
  const tokenCounts=new Map(labels.map(label=>[label,[2,12].includes(label)?1:2]));
  const glyphWidth=20,glyphHeight=16;
  function glyph(image,left,top,width,height,threshold) {
    const points=[];
    const rows=[];
    for (let y=0;y<height;y++) {
      const row=[];
      for (let x=0;x<width;x++) {
        const color=pixel(image,left+x,top+y);
        if (color && Math.min(...color)<threshold) row.push(x);
      }
      rows.push(row);
    }
    const first=rows.findIndex(row=>row.length>0);
    if (first<0) return null;
    for (let y=first;y<rows.length && rows[y].length;y++) {
      points.push(...rows[y].map(x=>[x,y]));
    }
    if (points.length<12) return null;
    const x0=Math.min(...points.map(p=>p[0])),x1=Math.max(...points.map(p=>p[0]));
    const y0=first,y1=points.at(-1)[1];
    if (y1-y0<3 || x1-x0<2) return null;
    const bits=new Uint8Array(glyphWidth*glyphHeight);
    for (let y=0;y<glyphHeight;y++) {
      for (let x=0;x<glyphWidth;x++) {
        const row=Math.round(y0+(y1-y0)*y/(glyphHeight-1));
        const col=Math.round(x0+(x1-x0)*x/(glyphWidth-1));
        bits[y*glyphWidth+x]=Number(rows[row].includes(col));
      }
    }
    return {bits,aspect:(x1-x0+1)/(y1-y0+1)};
  }

  function makeNumberTemplates() {
    const canvas=new OffscreenCanvas(75,50);
    const ctx=canvas.getContext('2d',{willReadFrequently:true});
    const templates=[];
    for (const font of ['Arial Black','Arial','Verdana','Trebuchet MS','Impact','Tahoma']) {
      for (const label of labels) {
        ctx.fillStyle='#fff';ctx.fillRect(0,0,75,50);
        ctx.fillStyle='#111';ctx.font=`900 28px "${font}"`;
        ctx.fillText(String(label),4,37);
        const sample=glyph(ctx.getImageData(0,0,75,50),0,0,75,50,132);
        if (sample) templates.push({label,...sample});
      }
    }
    return templates;
  }

  let templates;
  function countPips(image,box) {
    const candidates=[];
    for (let y=Math.ceil(box.top+box.h*0.75);y<box.top+box.h*0.94;y++) {
      const runs=[];
      let width=0;
      for (let x=Math.ceil(box.left+box.w*0.15);x<=box.left+box.w*0.85;x++) {
        const color=pixel(image,x,y);
        if (color && Math.min(...color)<160) width++;
        else if (width) {runs.push(width);width=0;}
      }
      if (width) runs.push(width);
      if (runs.length>=1 && runs.length<=5 && runs.every(run=>run<=box.w*0.12)) candidates.push(runs.length);
    }
    return candidates.at(-1)??null;
  }

  function rankNumbers(image,box) {
    const sample=glyph(image,box.left+box.w*0.10,box.top+box.h*0.10,
      Math.floor(box.w*0.80),Math.floor(box.h*0.68),145);
    if (!sample) return [];
    const pips=countPips(image,box);
    templates??=makeNumberTemplates();
    const best=new Map();
    for (const template of templates) {
      let difference=0;
      for (let i=0;i<sample.bits.length;i++) difference+=sample.bits[i]!==template.bits[i];
      const expectedPips=6-Math.abs(7-template.label);
      const pipPenalty=pips && pips!==expectedPips?0.09:0;
      const distance=difference/sample.bits.length+0.18*Math.abs(sample.aspect-template.aspect)+pipPenalty;
      best.set(template.label,Math.min(distance,best.get(template.label)??Infinity));
    }
    return [...best].sort((a,b)=>a[1]-b[1]);
  }

  function resolveNumbers(readings) {
    const remaining=new Map(tokenCounts);
    const resolved=readings.map(()=>null);
    const order=readings.map((options,index)=>({index,gap:options[1]?.[1]-options[0]?.[1]}))
      .filter(({gap})=>Number.isFinite(gap)).sort((a,b)=>b.gap-a.gap);
    for (const {index,gap} of order) {
      const [value,distance]=readings[index][0];
      if (gap<0.026 || distance>0.38 || !remaining.get(value)) continue;
      remaining.set(value,remaining.get(value)-1);
      resolved[index]={value,confidence:Math.round((1-distance)*100)};
    }
    for (const {index} of order) {
      if (resolved[index]) continue;
      const available=readings[index].filter(([value])=>remaining.get(value)>0);
      const [best,next]=available;
      if (!best || best[1]>0.35 || best[1]-readings[index][0][1]>0.075
        || (next && next[1]-best[1]<0.022)) continue;
      remaining.set(best[0],remaining.get(best[0])-1);
      resolved[index]={value:best[0],confidence:Math.round((1-best[1])*100)};
    }
    return resolved;
  }

  function paint(color) {
    if (!color) return null;
    const [r,g,b]=color;
    if (r>125 && r>1.65*g && r>1.6*b && g<105) return 'red';
    if (b>130 && b>1.55*r && b>1.19*g) return 'blue';
    if (r>194 && g>105 && g<182 && b<105 && r>1.27*g) return 'orange';
    if (Math.max(...color)<104 && Math.max(...color)-Math.min(...color)<25) return 'dark';
    return null;
  }

  function roadAt(image,first,second,unit) {
    const [ax,ay]=first,[bx,by]=second;
    const length=Math.hypot(bx-ax,by-ay);
    const nx=(by-ay)/length,ny=(ax-bx)/length;
    const votes=new Map();
    for (const fraction of [0.24,0.37,0.50,0.63,0.76]) {
      const x=ax+(bx-ax)*fraction,y=ay+(by-ay)*fraction;
      const center=pixel(image,x,y);
      const color=paint(center);
      if (!color) continue;
      const sides=[-1,1].map(side=>pixel(image,x+side*nx*unit*0.2,y+side*ny*unit*0.2));
      if (sides.some(side=>paint(side)===color)) continue;
      votes.set(color,(votes.get(color)??0)+1);
    }
    const best=[...votes].sort((a,b)=>b[1]-a[1])[0];
    return best && best[1]>=4?best[0]:null;
  }

  function pieceAt(image,x,y,unit) {
    const votes=new Map();
    for (const row of [-0.34,-0.22,-0.10]) {
      const colors=[-0.15,-0.08,0,0.08,0.15].map(col=>paint(pixel(image,x+col*unit,y+row*unit)));
      if (colors[2] && colors.filter(color=>color===colors[2]).length>=4) {
        votes.set(colors[2],(votes.get(colors[2])??0)+1);
      }
    }
    return [...votes].find(([,count])=>count>=2)?.[0]??null;
  }

  const portPalette=[...palette.filter(([name])=>name!=='desert'),['general',[38,114,211]]];
  function portAt(image,boxes,first,second,center,unit) {
    const mx=(first[0]+second[0])/2,my=(first[1]+second[1])/2;
    const dx=second[0]-first[0],dy=second[1]-first[1];
    const length=Math.hypot(dx,dy);
    const direction=(mx-center[0])*dy-(my-center[1])*dx>=0?1:-1;
    const targetX=mx+direction*dy/length*unit*1.04,targetY=my-direction*dx/length*unit*1.04;
    const near=boxes.map(box=>({box,distance:Math.hypot(box.x-targetX,box.y-targetY)}))
      .filter(({box,distance})=>box.w>=unit*0.26 && box.w<=unit*0.70 && box.h<=unit*0.46
        && box.w>box.h*1.04 && distance<=unit*0.51).sort((a,b)=>a.distance-b.distance);
    if (!near.length) return null;
    const [{box,distance}]=near;
    const votes=new Map();
    for (const dy of [-0.38,-0.30,-0.22]) {
      for (const dx of [-0.15,0,0.15]) {
        const color=pixel(image,box.x+dx*unit,box.y+dy*unit);
        if (!color) continue;
        const [best]=portPalette.map(([name,rgb])=>[name,Math.hypot(...rgb.map((value,i)=>value-color[i]))])
          .sort((a,b)=>a[1]-b[1]);
        if (best[1]<83) votes.set(best[0],(votes.get(best[0])??0)+1);
      }
    }
    const [best,next]=[...votes].sort((a,b)=>b[1]-a[1]);
    if (!best || best[1]<4 || best[1]<(next?.[1]??0)+2) return null;
    return {terrain:best[0],ratio:best[0]==='general'?3:2,label:box,distance};
  }

  async function readFrame(frame, viewport, boardRect) {
    const image=await createImageBitmap(await (await fetch(frame)).blob());
    const scaleX=image.width/viewport.width,scaleY=image.height/viewport.height;
    const x=Math.max(0,Math.floor(boardRect.left*scaleX)),y=Math.max(0,Math.floor(boardRect.top*scaleY));
    const w=Math.min(image.width-x,Math.ceil(boardRect.right*scaleX)-x);
    const h=Math.min(image.height-y,Math.ceil(boardRect.bottom*scaleY)-y);
    if (w<100 || h<100) {image.close();return null;}
    const stride=Math.min(1,1000/w);
    const canvas=new OffscreenCanvas(Math.round(w*stride),Math.round(h*stride));
    const ctx=canvas.getContext('2d',{willReadFrequently:true});
    ctx.drawImage(image,x,y,w,h,0,0,canvas.width,canvas.height);
    image.close();
    const pixels=ctx.getImageData(0,0,canvas.width,canvas.height);
    const boxes=lightComponents(pixels);
    const grid=fitBoard(boxes.filter(box=>box.w/box.h>=0.78 && box.w/box.h<=1.25));
    if (!grid) return null;

    const geometricTop=grid.top-grid.unitY*0.62;
    const point=(cx,cy)=>({
      x:(x+(grid.left+cx*grid.unitX)/stride)/scaleX,
      y:(y+(geometricTop+cy*grid.unitY)/stride)/scaleY,
    });
    const imagePoint=([cx,cy])=>[grid.left+cx*grid.unitX,geometricTop+cy*grid.unitY];
    const numbers=resolveNumbers(grid.matches.map(box=>box?rankNumbers(pixels,box):[]));
    const tiles=centers.map(([cx,cy],id)=>{
      const terrain=terrainAt(pixels,grid.left+cx*grid.unitX,geometricTop+cy*grid.unitY,grid.unitX,grid.unitY);
      const token=numbers[id];
      return {id,...point(cx,cy),terrain,number:terrain==='desert'?0:token?.value??null,
        numberConfidence:token?.confidence??null};
    });
    const paths=edges.map(([a,b],id)=>{
      const coast=neighborCounts.get(`${a},${b}`)===1;
      const first=imagePoint(vertices[a]),second=imagePoint(vertices[b]);
      const port=coast?portAt(pixels,boxes,first,second,imagePoint([0,0]),grid.unitX):null;
      return {id,a,b,coast,roadColor:roadAt(pixels,first,second,grid.unitX),port};
    });
    const portCandidates=new Map();
    for (const path of paths) {
      if (!path.port) continue;
      const previous=portCandidates.get(path.port.label);
      if (!previous || path.port.distance<previous.port.distance) portCandidates.set(path.port.label,path);
    }
    const ports=[...portCandidates.values()].map(({id,a,b,port})=>({edge:id,a,b,terrain:port.terrain,ratio:port.ratio}));
    return {tiles,matchedBadges:grid.count,ports,
      vertices:vertices.map(([cx,cy],id)=>({id,...point(cx,cy),
        pieceColor:pieceAt(pixels,...imagePoint([cx,cy]),grid.unitX)})),
      edges:paths.map(({port,...path})=>path),
    };
  }

  globalThis.catanBotColonistBoard={readFrame};
})();
