const fs=require('fs'), path=require('path');
const {vocabulary,makeModel,ids,gradient}=require('./model');
const facts=JSON.parse(fs.readFileSync(path.join(__dirname,'data.json'),'utf8'));
if(!facts.length) throw Error('Add facts to data.json first.');
const m=makeModel(vocabulary(facts));
const samples=facts.flatMap(f=>f.keywords.map(k=>{
  const prefix=[0,...ids(m,k),1], answer=[...ids(m,f.text),2];
  const seq=[...prefix,...answer];
  if(seq.length>m.context+1) throw Error('Fact exceeds context length.');
  return [seq.slice(0,-1),seq.slice(1).map((v,i)=>i+1<prefix.length?-1:v)];
}));
const moments={}, variance={};
for(const [k,v] of Object.entries(m.p)) {
  moments[k]=new Float64Array(v.length); variance[k]=new Float64Array(v.length);
}
let step=0, seed=123;
function random() {seed=(1664525*seed+1013904223)>>>0;return seed/4294967296;}
for(let epoch=1;epoch<=120;epoch++) {
  const order=samples.slice();
  for(let i=order.length-1;i>0;i--) {
    const j=Math.floor(random()*(i+1)); [order[i],order[j]]=[order[j],order[i]];
  }
  let loss=0;
  for(const [tokens,targets] of order) {
    const result=gradient(m,tokens,targets); loss+=result.loss; step++;
    const c1=1-Math.pow(.9,step), c2=1-Math.pow(.999,step);
    for(const [k,v] of Object.entries(m.p)) {
      const a=moments[k], b=variance[k], g=result.g[k];
      for(let i=0;i<v.length;i++) {
        a[i]=.9*a[i]+.1*g[i]; b[i]=.999*b[i]+.001*g[i]*g[i];
        v[i]-=.003*(a[i]/c1)/(Math.sqrt(b[i]/c2)+1e-8);
      }
    }
  }
  if(epoch===1 || epoch%20===0) console.log('Epoch',epoch,'loss',(loss/order.length).toFixed(4));
}
fs.writeFileSync(path.join(__dirname,'model.json'),JSON.stringify(m));
console.log('Saved model.json');
