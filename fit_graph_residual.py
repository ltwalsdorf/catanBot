"""Small NumPy graph network trained from paired legal whole-game outcomes."""
import numpy as np
from board import NEIGHBORS
from planning_graph_residual import WIDTH,INPUTS,HEADS

def arrays(rows):
    n=len(rows)
    x=np.asarray([r[1] for r in rows],dtype=np.float32)
    adj=np.zeros((n,len(NEIGHBORS),len(NEIGHBORS)),dtype=np.float32)
    for v,ns in enumerate(NEIGHBORS):
        adj[:,v,list(ns)]=np.asarray([r[2][v] for r in rows],dtype=np.float32)
    anchor=np.asarray([r[3] for r in rows],dtype=np.int32)
    alt=np.asarray([r[4] for r in rows],dtype=np.int32)
    mode=np.asarray([r[5] for r in rows],dtype=np.int32)
    base=np.asarray([r[6] for r in rows],dtype=np.float32)
    y=np.asarray([(r[7][0]-r[8][0])+.036*(r[7][1]-r[8][1]) for r in rows],dtype=np.float32)
    return x,adj,anchor,alt,mode,base,y

def forward(P,X,A,IA,IB,M,C,messages):
    w0,b0,sw,mw,b1,head,base=P
    hidden=np.tanh(X@w0+b0)
    msg=A@hidden if messages else np.zeros_like(hidden)
    out=np.tanh(hidden@sw+msg@mw+b1)
    ix=np.arange(len(X))[:,None]
    pooled=.5*(out[ix,IB].sum(axis=1)-out[ix,IA].sum(axis=1))
    score=(pooled*head[M]).sum(axis=1)+base[M]*C
    return score,(hidden,msg,out,pooled)

def fit_network(train,validation,train_weights,messages,seed,epochs=84):
    X,A,IA,IB,M,C,Y=arrays(train)
    V=arrays(validation)
    w=np.asarray(train_weights,dtype=np.float32)
    rng=np.random.default_rng(seed)
    p=[rng.normal(0,.22,(INPUTS,WIDTH)),np.zeros(WIDTH),
       rng.normal(0,.22,(WIDTH,WIDTH)),rng.normal(0,.20,(WIDTH,WIDTH)) if messages else np.zeros((WIDTH,WIDTH)),
       np.zeros(WIDTH),rng.normal(0,.12,(HEADS,WIDTH)),np.full(HEADS,.06)]
    p=[x.astype(np.float32) for x in p]
    avg=[np.zeros_like(x) for x in p];var=[np.zeros_like(x) for x in p]
    step=0;best=None;log=[];regularize=.003
    for epoch in range(epochs):
        ids=rng.permutation(len(train))
        for sl in range(0,len(ids),64):
            inds=ids[sl:sl+64];x,a,ia,ib,m,c,y= (z[inds] for z in (X,A,IA,IB,M,C,Y))
            ww=w[inds]
            pred,(h,n,o,d)=forward(p,x,a,ia,ib,m,c,messages)
            err=(pred-y)*ww/ww.sum()
            q=np.zeros_like(o)
            e=.5*err[:,None]*p[5][m]
            idx=np.arange(len(inds))
            for col in (0,1):
                np.add.at(q,(idx,ib[:,col]),e)
                np.add.at(q,(idx,ia[:,col]),-e)
            gz=q*(1-o*o)
            gh=gz@p[2].T
            if messages:gh+=np.swapaxes(a,1,2)@(gz@p[3].T)
            gh*=1-h*h
            g0=x.reshape(-1,INPUTS).T@gh.reshape(-1,WIDTH)
            gself=h.reshape(-1,WIDTH).T@gz.reshape(-1,WIDTH)
            gmsg=n.reshape(-1,WIDTH).T@gz.reshape(-1,WIDTH)
            ghead=np.zeros_like(p[5]);gbase=np.zeros_like(p[6])
            np.add.at(ghead,m,d*err[:,None]);np.add.at(gbase,m,c*err)
            grad=[g0,gh.sum(axis=(0,1)),gself,gmsg,gz.sum(axis=(0,1)),ghead,gbase]
            step+=1
            for j,(g,z) in enumerate(zip(grad,p)):
                if not messages and j==3:continue
                g+=regularize*z
                avg[j]=.9*avg[j]+.1*g
                var[j]=.999*var[j]+.001*g*g
                z-=.008*(avg[j]/(1-.9**step))/((var[j]/(1-.999**step))**.5+1e-7)
        if epoch%4==3 or epoch==epochs-1:
            pred,_=forward(p,*V[:-1],messages)
            y=V[-1]
            loss=float(np.mean((pred-y)**2))
            nonzero=(y!=0)
            sign=float(np.mean((pred[nonzero]>0)==(y[nonzero]>0))) if nonzero.any() else 0.
            log.append({"epoch":epoch+1,"heldback_mse":loss,"heldback_directional":sign})
            if best is None or loss<best[0]:best=(loss,[x.copy() for x in p],epoch+1)
    _,best_p,epoch=best
    a,b0,s,m,b1,h,t=best_p
    q=lambda x:np.round(x.astype(np.float64),5).tolist()
    model={"w0":q(a.T),"b0":q(b0),"self":q(s.T),"msg":q(m.T),"b1":q(b1),"head":q(h),"base":q(t)}
    return model,{"best_epoch":epoch,"best_mse":best[0],"baseline_zero_mse":float(np.mean(V[-1]**2)),"curve":log}
