const fs=require('fs'), path=require('path'), readline=require('readline');
const {tokenize,ids,forward}=require('./model');
const m=JSON.parse(fs.readFileSync(path.join(__dirname,'model.json'),'utf8'));
const facts=JSON.parse(fs.readFileSync(path.join(__dirname,'data.json'),'utf8'));
const casing=new Map();
function similar(a,b) {
  if(a===b) return true;
  if(Math.min(a.length,b.length)<5 || Math.abs(a.length-b.length)>1) return false;
  let row=Array.from({length:b.length+1},(_,i)=>i);
  for(let i=1;i<=a.length;i++) {
    const next=[i];
    for(let j=1;j<=b.length;j++) next[j]=Math.min(next[j-1]+1,row[j]+1,row[j-1]+(a[i-1]===b[j-1]?0:1));
    row=next;
  }
  return row[b.length]<=1;
}
for(const f of facts) for(const word of f.text.match(/[A-Za-z0-9]+/g) || []) {
  if(/[A-Z]/.test(word[0]) && word !== 'My' && word !== 'I') casing.set(word.toLowerCase(),word);
}
function answer(question) {
  const words=new Set(tokenize(question));
  let best=null, score=0;
  for(const f of facts) for(const keyword of f.keywords) {
    const terms=tokenize(keyword);
    const matches=terms.filter(t=>[...words].some(w=>similar(t,w))).length;
    const s=matches ? matches/terms.length + matches*.1 : 0;
    if(s>score) {score=s;best=keyword;}
  }
  if(!best) return 'I could not identify a related personal fact.';
  const seq=[0,...ids(m,best),1], result=[];
  for(let i=0;i<32;i++) {
    const logits=forward(m,seq.slice(-m.context)).logits.at(-1);
    let next=0; for(let j=1;j<logits.length;j++) if(logits[j]>logits[next]) next=j;
    if(next<4) break;
    result.push(m.vocab[next]); seq.push(next);
  }
  const text=result.map(w=>casing.get(w) || w).join(' ').replace(/\s+([.,!?])/g,'$1')
    .replace(/\bi\b/g,'I');
  return text ? text[0].toUpperCase()+text.slice(1) : '(empty response)';
}
if(process.argv.length>2) console.log(answer(process.argv.slice(2).join(' ')));
else {
  const rl=readline.createInterface({input:process.stdin,output:process.stdout});
  function prompt() {rl.question('You: ',q=>{if(q.trim()==='/exit') return rl.close(); console.log('Model:',answer(q));prompt();});}
  prompt();
}
