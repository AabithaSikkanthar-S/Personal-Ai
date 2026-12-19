const fs = require('fs');
const tokenize = s => s.toLowerCase().match(/[a-z0-9]+|[^\s\w]/g) || [];
const special = ['<bos>', '<answer>', '<eos>', '<unk>'];
function vocabulary(facts) {
  return [...new Set([...special, ...facts.flatMap(f =>
    [f.text, ...f.keywords].flatMap(tokenize))])];
}
function makeModel(vocab, d = 24, context = 48) {
  let seed = 42;
  function rand() { seed = (1664525 * seed + 1013904223) >>> 0; return seed / 4294967296; }
  const p = {};
  function init(name, n, scale) {
    p[name] = Array.from({length:n}, () => (rand()*2-1)*scale);
  }
  init('emb', vocab.length*d, .15); init('pos', context*d, .05);
  for (const k of ['q','k','v','o','f1','f2']) init(k,d*d, 1/Math.sqrt(d));
  init('out',d*vocab.length, 1/Math.sqrt(d));
  init('bias',vocab.length,0);
  return {vocab,d,context,p};
}
function ids(model, text) {
  return tokenize(text).map(t => {const i=model.vocab.indexOf(t); return i<0?3:i;});
}
// Single causal attention block with residual connections and a tanh feed forward layer.
function forward(m, tokens) {
  const {d,p,vocab} = m, n=tokens.length, V=vocab.length;
  const vec = () => new Float64Array(d);
  const X=[], Q=[], K=[], U=[], A=[], H=[], F=[], Z=[], logits=[];
  function mul(x,w,cols) {
    const y=new Float64Array(cols);
    for(let i=0;i<d;i++) for(let j=0;j<cols;j++) y[j]+=x[i]*w[i*cols+j];
    return y;
  }
  for(let t=0;t<n;t++) {
    const x=vec();
    for(let j=0;j<d;j++) x[j]=p.emb[tokens[t]*d+j]+p.pos[t*d+j];
    X.push(x); Q.push(mul(x,p.q,d)); K.push(mul(x,p.k,d)); U.push(mul(x,p.v,d));
  }
  for(let t=0;t<n;t++) {
    const a=new Float64Array(t+1);
    for(let s=0;s<=t;s++) for(let j=0;j<d;j++) a[s]+=Q[t][j]*K[s][j]/Math.sqrt(d);
    const max=Math.max(...a); let sum=0;
    for(let s=0;s<=t;s++) {a[s]=Math.exp(a[s]-max);sum+=a[s];}
    for(let s=0;s<=t;s++) a[s]/=sum;
    A.push(a);
    const u=vec();
    for(let s=0;s<=t;s++) for(let j=0;j<d;j++) u[j]+=a[s]*U[s][j];
    const o=mul(u,p.o,d), h=vec();
    for(let j=0;j<d;j++) h[j]=X[t][j]+o[j];
    H.push(h);
    const f=mul(h,p.f1,d); for(let j=0;j<d;j++) f[j]=Math.tanh(f[j]);
    F.push(f);
    const z=mul(f,p.f2,d); for(let j=0;j<d;j++) z[j]+=h[j];
    Z.push(z); const l=mul(z,p.out,V);
    for(let j=0;j<V;j++) l[j]+=p.bias[j];
    logits.push(l);
  }
  return {X,Q,K,U,A,H,F,Z,logits};
}
function gradient(m,tokens,targets) {
  const {d,p,vocab}=m, V=vocab.length, n=tokens.length;
  const g=Object.fromEntries(Object.entries(p).map(([k,v])=>[k,new Float64Array(v.length)]));
  const c=forward(m,tokens), zeros=()=>new Float64Array(d);
  const dX=Array.from({length:n},zeros), dQ=Array.from({length:n},zeros);
  const dK=Array.from({length:n},zeros), dU=Array.from({length:n},zeros);
  function back(x,w,gw,dy,cols) {
    const dx=zeros();
    for(let i=0;i<d;i++) for(let j=0;j<cols;j++) {
      gw[i*cols+j]+=x[i]*dy[j]; dx[i]+=w[i*cols+j]*dy[j];
    }
    return dx;
  }
  let loss=0, count=targets.filter(t=>t>=0).length;
  for(let t=0;t<n;t++) {
    if(targets[t]<0) continue;
    const l=c.logits[t], max=Math.max(...l), dy=new Float64Array(V);
    let sum=0; for(let j=0;j<V;j++) {dy[j]=Math.exp(l[j]-max);sum+=dy[j];}
    loss+=Math.log(sum)+max-l[targets[t]];
    for(let j=0;j<V;j++) dy[j]/=sum;
    dy[targets[t]]-=1;
    for(let j=0;j<V;j++) {dy[j]/=count;g.bias[j]+=dy[j];}
    const dz=back(c.Z[t],p.out,g.out,dy,V);
    const df=back(c.F[t],p.f2,g.f2,dz,d);
    for(let j=0;j<d;j++) df[j]*=1-c.F[t][j]**2;
    const dh=back(c.H[t],p.f1,g.f1,df,d);
    for(let j=0;j<d;j++) {dh[j]+=dz[j]; dX[t][j]+=dh[j];}
    const u=zeros();
    for(let s=0;s<=t;s++) for(let j=0;j<d;j++) u[j]+=c.A[t][s]*c.U[s][j];
    const du=back(u,p.o,g.o,dh,d), da=new Float64Array(t+1);
    let avg=0;
    for(let s=0;s<=t;s++) {
      for(let j=0;j<d;j++) {da[s]+=du[j]*c.U[s][j];dU[s][j]+=c.A[t][s]*du[j];}
      avg+=c.A[t][s]*da[s];
    }
    for(let s=0;s<=t;s++) {
      const ds=c.A[t][s]*(da[s]-avg)/Math.sqrt(d);
      for(let j=0;j<d;j++) {dQ[t][j]+=ds*c.K[s][j];dK[s][j]+=ds*c.Q[t][j];}
    }
  }
  for(let t=0;t<n;t++) {
    const a=back(c.X[t],p.q,g.q,dQ[t],d);
    const b=back(c.X[t],p.k,g.k,dK[t],d);
    const e=back(c.X[t],p.v,g.v,dU[t],d);
    for(let j=0;j<d;j++) {
      const dx=dX[t][j]+a[j]+b[j]+e[j];
      g.emb[tokens[t]*d+j]+=dx;g.pos[t*d+j]+=dx;
    }
  }
  return {g,loss:loss/count};
}
module.exports={tokenize,vocabulary,makeModel,ids,forward,gradient};
