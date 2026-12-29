const $=id=>document.getElementById(id);
const canvas=$('image'), ctx=canvas.getContext('2d');
const pct=x=>x===null?'—':(100*x).toFixed(1)+'%';
let input, mode='clean', selected=3;

function active() {return $('fit').value==='aug' ? MODEL.augmented : MODEL;}
function predict(pixels) {
  const logits=active().weights.map((row,i)=>row.reduce((s,w,j)=>s+w*pixels[j],active().bias[i]));
  const max=Math.max(...logits);
  const probs=logits.map(x=>Math.exp(x-max));
  const sum=probs.reduce((s,x)=>s+x,0);
  return probs.map(x=>x/sum);
}

function transform() {
  if(mode==='shift') return input.map((_,i)=>i%8 ? input[i-1] : 0);
  if(mode==='noise') {
    // Seeded illustration. The test report uses a separate NumPy random stream.
    let seed=57;
    const rand=()=>((seed=seed*16807%2147483647)/2147483647);
    return input.map(x=>Math.min(1,Math.max(0,x+.23*Math.sqrt(-2*Math.log(rand()))*Math.cos(2*Math.PI*rand()))));
  }
  return input;
}

function render() {
  const level=parseInt($('target').value), q=active().thresholds[level];
  const image=transform();
  ctx.fillStyle='#292843'; ctx.fillRect(0,0,320,320);
  image.forEach((x,i)=>{
    ctx.fillStyle=`rgb(${25+210*x},${23+210*x},${49+206*x})`;
    ctx.fillRect((i%8)*40+1,Math.floor(i/8)*40+1,38,38);
  });
  const scores=predict(image).map((p,d)=>({p,d})).sort((a,b)=>b.p-a.p);
  const members=scores.filter(x=>1-x.p<=q).map(x=>x.d);
  const blank=image.every(x=>x===0);
  $('decision').textContent=blank?'No input':members.length===1?'Single label':'Review';
  $('top').textContent=blank?'–':scores[0].d;
  $('set').textContent=blank?'Draw a digit':('Prediction set  { '+members.join(', ')+' }');
  $('why').textContent=blank?'Use the grid or a sample.':members.length===1?'One digit passed the cutoff.':members.length?'Multiple candidates qualify.':'No digit passed the cutoff.';
  $('bars').innerHTML=blank?'':scores.slice(0,5).map(x=>`<div class="bar mono"><span>${x.d}</span>
    <div class="track"><i style="width:${pct(x.p)}"></i></div><b>${pct(x.p)}</b></div>`).join('');
  $('threshold').textContent=`A digit enters the set when its predicted probability is at least ${pct(1-q)}. Only a one-digit set gets an automatic decision.`;
  $('condition').textContent=({clean:'Original',shift:'One-pixel shift',noise:'Gaussian noise'})[mode]+' · test results';
  const r=active().results[mode][level];
  $('metrics').innerHTML=[['Top-1 accuracy',r.accuracy],['Set coverage',r.set_coverage],['Sent to review',r.review_rate],['Accepted accuracy',r.accepted_accuracy]].map(([label,n])=>`<div class="metric"><span>${label}</span><b>${pct(n)}</b></div>`).join('');
  for(const b of $('conditions').children) b.setAttribute('aria-pressed',b.dataset.key===mode);
  for(const b of $('examples').children) b.setAttribute('aria-pressed',Number(b.textContent)===selected);
}
function choose(i) {
  selected=i;
  input=MODEL.examples[i].map(x=>x/16);
  render();
}
for(let n=0;n<10;n++){
  const b=document.createElement('button');
  b.textContent=n; b.onclick=()=>choose(n); $('examples').append(b);
}
for(const b of $('conditions').children) b.onclick=()=>{mode=b.dataset.key;render();};
$('fit').onchange=$('target').onchange=render;
$('clear').onclick=()=>{mode='clean';input=Array(64).fill(0);selected=null;render();};
function paint(e) {
  const box=canvas.getBoundingClientRect();
  const x=Math.floor((e.clientX-box.left)/box.width*8), y=Math.floor((e.clientY-box.top)/box.height*8);
  if(x>=0 && y>=0 && x<8 && y<8){input[x+y*8]=1; selected=null;mode='clean';render();}
}
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);paint(e);};
canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId))paint(e);};
choose(3);
