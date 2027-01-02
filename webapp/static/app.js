const $=s=>document.querySelector(s);
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const icons=[
'<rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="8" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/><rect x="13" y="13" width="8" height="8" rx="2"/>',
'<path d="m8 5 11 7-11 7z"/>',
'<rect x="2" y="8" width="5" height="8" rx="1"/><rect x="10" y="8" width="5" height="8" rx="1"/><rect x="18" y="8" width="4" height="8" rx="1"/><path d="M7 12h3m5 0h3"/>',
'<path d="M4 20V9m6 11V4m6 16v-8m5 8H2"/>',
'<circle cx="5" cy="12" r="3"/><circle cx="18" cy="5" r="3"/><circle cx="18" cy="19" r="3"/><path d="m8 11 7-5m-7 7 7 5"/>',
'<path d="M4 5c4-2 6-1 8 1 2-2 4-3 8-1v14c-4-2-6-1-8 1-2-2-4-3-8-1zM12 6v14"/>',
'<path d="M3 13h4l3-8 4 15 3-7h4"/>'];
const names=['Overview','Interactive demo','Workflow','Strategy comparison','Graph explorer','Methodology','System status'];
const ids=['overview','demo','workflow','compare','graph','method','status'];
let page='overview', statusData=null, reportData=null, lastRun=null, sessionRuns=[], selectedStage=0, graphRun=null, demoChoice={split:'dev',qid:'',mode:'never_expand',checkpoint:''};
const icon=i=>'<svg viewBox="0 0 24 24">'+icons[i]+'</svg>';
function nav(){ $('#nav').innerHTML=ids.map((id,i)=>'<button class="nav-item '+(page===id?'active':'')+'" data-page="'+id+'">'+icon(i)+names[i]+'</button>').join('');}
function go(id){page=id;$('#sidebar').classList.remove('open');location.hash=id;render();}
$('#nav').onclick=e=>{let b=e.target.closest('[data-page]');if(b)go(b.dataset.page)};
$('#menu').onclick=()=>$('#sidebar').classList.toggle('open');
$('#closeMenu').onclick=()=>$('#sidebar').classList.remove('open');
document.addEventListener('keydown',e=>{if(e.key==='Escape')$('#sidebar').classList.remove('open')});
document.addEventListener('click',e=>{if(!e.target.closest('#sidebar')&&!e.target.closest('#menu'))$('#sidebar').classList.remove('open')});
window.addEventListener('hashchange',()=>{let p=location.hash.slice(1);if(ids.includes(p)&&p!==page){page=p;render()}});
async function api(path,options){let r=await fetch(path,options);let j=await r.json();if(!r.ok)throw Error(typeof j.detail==='string'?j.detail:JSON.stringify(j.detail));return j}
const title=(ey,h,sub)=>'<div class="page-title"><div class="eyebrow">'+ey+'</div><h1>'+h+'</h1><p>'+sub+'</p></div>';
const head=(h,p='',tag='')=>'<div class="section-head"><div><h2>'+h+'</h2><p>'+p+'</p></div>'+(tag?'<span class="tag">'+tag+'</span>':'')+'</div>';
const metric=(label,value,note,color='var(--cyan)')=>'<div class="card metric" style="--accent:'+color+'"><div class="label">'+label+'</div><strong>'+value+'</strong><small>'+note+'</small></div>';
const stages=[
['Dataset preprocessing','Normalize candidate paragraphs and separate gold annotations.'],
['Embedding','Encode questions and paragraphs with the pinned MiniLM model.'],
['Hybrid anchors','Rank candidates using semantic, BM25 and community scores.'],
['Graph construction','Build paragraph and entity relations with Louvain communities.'],
['Candidate expansion','Discover eligible neighbors within the question’s candidates.'],
['Policy decision','PPO selects STOP or EXPAND from a bounded observation.'],
['Evidence collection','Accumulate anchors and any expanded paragraphs.'],
['Evaluation','Measure evidence overlap and retrieval cost when labels exist.']];
function pipeline(active=false){return '<div class="pipeline">'+stages.map((s,i)=>'<button class="stage '+(selectedStage===i?'selected ':'')+(active&&lastRun&&((i===2||i===6||(i===7&&lastRun.metrics))||(i===4&&!['dense_only','never_expand'].includes(lastRun.mode))||(i===5&&lastRun.mode==='ppo'))?'executed':'')+'" data-stage="'+i+'"><span class="num">0'+(i+1)+'</span><h3>'+s[0]+'</h3><small>'+s[1]+'</small></button>').join('')+'</div>'}
function heroArt(){
const pts=[[47,145],[91,65],[95,218],[150,127],[188,45],[207,205],[255,112],[292,184],[327,66],[353,140],[150,257],[270,260]];
let lines=[[0,1],[0,2],[0,3],[1,3],[1,4],[2,3],[2,10],[3,4],[3,5],[3,6],[4,6],[4,8],[5,6],[5,7],[5,10],[5,11],[6,7],[6,8],[6,9],[7,9],[7,11],[8,9],[9,11]];
return '<svg class="hero-art" viewBox="0 0 390 290" aria-label="Illustration of graph retrieval architecture"><defs><radialGradient id="gl"><stop stop-color="#5edcec" stop-opacity=".19"/><stop offset="1" stop-color="#5edcec" stop-opacity="0"/></radialGradient><pattern id="grid" width="22" height="22" patternUnits="userSpaceOnUse"><path d="M22 0H0V22" stroke="#7894bc" stroke-opacity=".14" fill="none"/></pattern></defs><rect width="390" height="290" fill="url(#grid)"/><ellipse cx="190" cy="140" rx="190" ry="140" fill="url(#gl)"/>'+lines.map(([a,b],i)=>'<line x1="'+pts[a][0]+'" y1="'+pts[a][1]+'" x2="'+pts[b][0]+'" y2="'+pts[b][1]+'" stroke="'+(i%4===0?'#a78bfa':'#4bb5c9')+'" stroke-opacity="'+(i%3===0?'.8':'.38')+'"/>').join('')+pts.map(([x,y],i)=>'<circle cx="'+x+'" cy="'+y+'" r="'+(i===3||i===6?11:7)+'" fill="'+(i%3===0?'#ad94ff':'#5cdeed')+'" opacity=".16"/><circle cx="'+x+'" cy="'+y+'" r="'+(i===3||i===6?5:3.5)+'" fill="'+(i%3===0?'#bdaaff':'#70e5f0')+'"/>').join('')+'</svg>'}
function overview(){return '<section class="hero"><div><div class="eyebrow">Research project / 01</div><h1>Lite<span>RAG</span></h1><h2>Reinforcement Learning-Based Adaptive Graph Retrieval</h2><p>Explore how a learned policy balances evidence quality and retrieval cost through bounded, graph-guided search.</p><div class="actions"><button class="primary" data-go="demo">Launch interactive demo →</button><button class="secondary" data-go="method">Explore methodology</button></div></div>'+heroArt()+'</section>'+
head('Holdout research results','Labeled development holdout · 500 questions · three PPO seeds','Recorded in README')+
'<div class="metrics">'+metric('PPO evidence F1','0.5327','± 0.0018 across seeds')+metric('Mean expansions','0.3340','Per question','var(--violet)')+metric('PPO objective','0.5260','F1 − 0.02 × expansions')+metric('Paired improvement','+0.0158','95% CI [0.0083, 0.0232]','var(--violet)')+'</div>'+
head('System architecture','From candidate text to evaluated evidence.')+pipeline()+
head('Research brief')+'<div class="two"><article class="panel"><h3>Problem statement</h3><p>Multi-hop questions require connected evidence. Fixed expansion can miss supporting passages or retrieve unnecessary context.</p><h3 class="spacer">Objectives</h3><p>Retrieve strong initial anchors, explore eligible graph neighbors and learn when additional evidence is worth the cost.</p></article><article class="panel"><h3>Dataset & technologies</h3><p>MuSiQue-Ans provides multi-hop questions and candidate paragraphs. Gold support labels are kept separate from inference inputs.</p><div class="chips">'+['MiniLM','BM25','spaCy','NetworkX','Louvain','Gymnasium','PPO'].map(t=>'<span class="chip">'+t+'</span>').join('')+'</div><p class="small">Results measure evidence retrieval. The extractive answer provider is a debugging heuristic.</p></article></div>'+
head('Attribution')+'<div class="panel"><p>Based on <a href="https://github.com/ChetanAnandN/LiteRag" target="_blank" rel="noopener">LiteRag by ChetanAnandN</a>. MuSiQue is distributed under <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a>. Consult the upstream repository for authorship and licensing.</p></div>'}
function workflow(){return title('System design','Workflow visualization','Select a stage to inspect its role. Cyan stages indicate operations represented in the latest retrieval run.')+pipeline(true)+'<div class="panel spacer"><div class="eyebrow">Stage 0'+(selectedStage+1)+'</div><h2 class="spacer">'+stages[selectedStage][0]+'</h2><p>'+stages[selectedStage][1]+'</p></div><div class="panel spacer"><h3>Policy action space</h3><p><b class="link">STOP</b> ends retrieval. <b class="link">EXPAND</b> retrieves one eligible frontier paragraph, subject to the budget and depth limit.</p>'+(lastRun?'<p>Latest run · '+esc(lastRun.mode)+' · '+lastRun.expansions+' expansions · '+Math.max(0,lastRun.budget-lastRun.expansions)+' remaining</p>':'<p>Run a retrieval to highlight execution stages.</p>')+'</div><div class="actions"><button class="primary" data-go="demo">Open interactive demo →</button></div>'}
function options(items,selected){return items.map(([v,t])=>'<option value="'+esc(v)+'" '+(v===selected?'selected':'')+'>'+esc(t)+'</option>').join('')}
const modeNames={dense_only:'Dense-only',never_expand:'Never-expand',always_expand:'Always-expand',heuristic_adaptive:'Heuristic-adaptive',random:'Random',ppo:'PPO'};
function demo(){
return title('Live inference','Interactive retrieval','Run a real dataset question through the existing LiteRAG retrieval implementation.')+
'<section class="panel"><div class="eyebrow">Run configuration</div><div class="formgrid"><label>Dataset split<select id="split">'+options(['train','dev','test','holdout'].map(x=>[x,x+((statusData?.splits.find(s=>s.id===x)?.items.find(i=>i.name==='Processed inputs')?.state==='MISSING')?' · missing':'')]),demoChoice.split)+'</select></label><label>Dataset question<select id="question"><option>Loading questions…</option></select></label><label>Retrieval strategy<select id="mode">'+options(Object.entries(modeNames),demoChoice.mode)+'</select></label></div>'+
'<label id="checkpointLabel" hidden>Trusted PPO checkpoint<select id="checkpoint">'+options((statusData?.checkpoints||[]).map(x=>[x,x]),demoChoice.checkpoint)+'</select></label><div id="demoNotice"></div><div class="actions"><button class="primary" id="run">▶ Run retrieval</button><button class="secondary" id="compareRun">Compare strategies</button></div></section><div id="runResult"></div>';
}
async function loadQuestions(){
let q=$('#question');if(!q)return;
q.disabled=true;$('#run').disabled=true;$('#compareRun').disabled=true;
try{let data=await api('/api/questions/'+demoChoice.split);if(!q.isConnected)return;
q.innerHTML=options(data.questions.map(r=>[r.id,r.question]),demoChoice.qid);
demoChoice.qid=q.value;
q.disabled=!data.questions.length;$('#run').disabled=q.disabled;$('#compareRun').disabled=q.disabled;
$('#demoNotice').innerHTML=data.message?'<div class="notice">'+esc(data.message)+' <button class="secondary" data-go="status">System status</button></div>':'';
}catch(e){$('#demoNotice').innerHTML='<div class="notice error">'+esc(e.message)+'</div>'}
updateCheckpoint();
}
function updateCheckpoint(){let l=$('#checkpointLabel');if(!l)return;l.hidden=demoChoice.mode!=='ppo';
if(!l.hidden&&!(statusData?.checkpoints||[]).length)$('#demoNotice').innerHTML='<div class="notice">PPO requires a trained checkpoint in checkpoints/. Select one after completing setup.</div>';
}
function bindDemo(){
$('#split').onchange=e=>{demoChoice.split=e.target.value;demoChoice.qid='';loadQuestions()};
$('#question').onchange=e=>demoChoice.qid=e.target.value;
$('#mode').onchange=e=>{demoChoice.mode=e.target.value;$('#demoNotice').innerHTML='';updateCheckpoint()};
$('#checkpoint').onchange=e=>demoChoice.checkpoint=e.target.value;
$('#run').onclick=()=>launch(false);$('#compareRun').onclick=()=>launch(true);loadQuestions();
if(lastRun)$('#runResult').innerHTML=renderResult(lastRun);
}
async function runJob(mode,choice){
let checkpoint=choice.checkpoint||statusData?.checkpoints?.[0]||null;
let j=await api('/api/runs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({split:choice.split,question_id:choice.qid,mode,checkpoint})});
while(true){await new Promise(r=>setTimeout(r,500));let s=await api('/api/runs/'+j.id);if(s.state==='complete')return s.result;if(s.state==='error')throw Error(s.error)}
}
async function launch(compare){
let out=$('#runResult');if(!out)return;
$('#run').disabled=true;$('#compareRun').disabled=true;
let modes=compare?Object.keys(modeNames):[demoChoice.mode];
let errors=[],current=[],choice={...demoChoice};
for(let m of modes){if(out.isConnected)out.innerHTML='<div class="notice busy">Running '+esc(modeNames[m])+' on CPU…</div>';
try{let r=await runJob(m,choice);lastRun=r;graphRun=r;current.push(r);sessionRuns.push(r)}catch(e){errors.push(modeNames[m]+': '+e.message)}}
if(out.isConnected){out.innerHTML=(errors.length?'<div class="notice error">'+errors.map(esc).join('<br>')+'</div>':'')+(compare?sessionTable(current):current.length?renderResult(current[0]):'')}
if($('#run')){$('#run').disabled=false;$('#compareRun').disabled=false}
}
function renderResult(r){
let map=Object.fromEntries(r.ranking.map(p=>[p.paragraph_id,p]));
let pmap=Object.fromEntries(r.evidence.map(p=>[p.id,p]));
let label=id=>pmap[id]?.title||map[id]?.entities?.[0]||id?.slice(0,14)||'—';
return head('Retrieval trace','Current session · '+esc(modeNames[r.mode]))+
'<div class="metrics">'+metric('Expansions',r.expansions,'Budget '+r.budget)+metric('Retrieval time',(r.seconds*1000).toFixed(1)+' ms','Measured locally','var(--violet)')+metric('Evidence',r.evidence.length,'Paragraphs returned')+metric('Evidence F1',r.metrics?r.metrics.f1.toFixed(4):'N/A',r.metrics?'Gold support labels':'No gold labels','var(--violet)')+'</div>'+
'<div class="panel spacer"><div class="eyebrow">Question</div><h2 class="spacer">'+esc(r.question)+'</h2><p class="mono">'+esc(r.question_id)+'</p></div>'+
'<p class="small spacer">Strategy · '+esc(modeNames[r.mode])+' · Graph edges examined · '+esc(r.edges_examined??'N/A')+' · Tokens · '+esc(r.retrieved_tokens??'N/A')+' · Objective · '+number(r.metrics?.objective)+'</p><div class="resultgrid"><section class="panel"><h2>Initial anchors</h2>'+r.anchors.map((id,i)=>'<div class="evidence"><h3>'+ (i+1)+'. '+esc(label(id))+'</h3><p class="small">Cosine '+(map[id]?.semantic??0).toFixed(3)+(map[id]?.combined!=null?' · Hybrid '+map[id].combined.toFixed(3):'')+'</p></div>').join('')+'</section>'+
'<section class="panel"><h2>Decision trace</h2>'+r.actions.map((a,i)=>'<div class="trace"><b>'+esc(a.action)+'</b> <span class="muted">· Step '+(i+1)+'</span><p class="small">'+esc([a.paragraph_id?'Added '+label(a.paragraph_id):null,a.reason].filter(Boolean).join(' · ')||'Decision recorded')+' · '+(a.remaining??Math.max(0,r.budget-i))+' budget remaining'+'</p>'+(a.frontier?'<details><summary>Eligible frontier ('+a.frontier.length+')</summary>'+a.frontier.map(f=>'<p class="mono">'+esc(label(f.paragraph_id))+' · '+f.score.toFixed(3)+' · depth '+f.depth+'</p>').join('')+'</details>':'')+'</div>').join('')+'</section></div>'+
'<section class="panel spacer"><h2>Retrieved evidence</h2>'+r.evidence.map((p,i)=>'<div class="evidence"><h3>['+(i+1)+'] '+esc(p.title)+(r.supporting_ids?.includes(p.id)?' <span class="badge ready">GOLD SUPPORT</span>':'')+'</h3><p>'+esc(p.text)+'</p><div class="mono muted">'+esc(p.id)+'</div></div>').join('')+'</section><div class="actions"><button class="secondary" data-go="workflow">View workflow</button><button class="secondary" id="openGraph">Explore this graph</button></div>';
}
function sessionTable(runs){if(!runs.length)return '<div class="empty">No successful runs yet.</div>';
return head('Session comparison','One question per run · local measurements')+table(runs.map(r=>({method:r.mode,f1:r.metrics?.f1,precision:r.metrics?.precision,recall:r.metrics?.recall,expansions:r.expansions,objective:r.metrics?.objective,latency:r.seconds*1000})))}
const fields=['precision','recall','f1','expansions','objective','latency'];
const fieldNames=['Precision','Recall','Evidence F1','Expansions','Objective','Latency (ms)'];
function number(v){return v!==null&&v!==undefined&&v!==''&&Number.isFinite(Number(v))?Number(v).toFixed(4):'—'}
function table(rows){return '<div class="panel tablewrap"><table><thead><tr><th>Strategy</th>'+fieldNames.map(n=>'<th>'+n+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr><td>'+esc(modeNames[r.method]||r.method)+'</td>'+fields.map(f=>'<td>'+number(r[f])+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'}
function comparison(){
return title('Evaluation','Strategy comparison','Inspect recorded holdout results and measurements from this session.')+
'<div class="panel"><label>Result source<select id="chartSource"><option value="recorded">Recorded experiment</option><option value="session">Current session</option></select></label><label class="spacer">Chart metric<select id="chartMetric">'+options(fields.map((f,i)=>[f,fieldNames[i]]),'f1')+'</select></label><div id="chart"></div></div>'+
head('Recorded experiment',esc(reportData?.source||'Loading report'))+((reportData?.discrepancies||[]).length?'<div class="notice">Local report differs from README: '+reportData.discrepancies.map(esc).join('<br>')+'</div>':'')+table(reportData?.rows||[])+
'<p class="small spacer">Objective = evidence F1 − 0.02 × mean expansions. Missing values are shown as —. Evidence scores do not measure answer accuracy.</p>'+
head('Current session','Individual question runs from this browser session')+(sessionRuns.length?sessionTable(sessionRuns):'<div class="empty">Run a comparison in the interactive demo to collect session results.</div>')+
'<div class="actions"><button class="primary" data-go="demo">Open demo</button></div>'}
function drawChart(){
let el=$('#chart');if(!el)return;let field=$('#chartMetric').value;
let session=$('#chartSource').value==='session';
let data=session?sessionRuns.map(r=>({method:r.mode,...r.metrics,expansions:r.expansions,latency:r.seconds*1000})):reportData?.rows||[];
let valid=data.filter(r=>r[field]!=null&&r[field]!==''&&Number.isFinite(Number(r[field])));
let max=Math.max(0,...valid.map(r=>Number(r[field])));
el.innerHTML='<p class="small spacer muted">'+(session?'Current session':'Recorded experiment')+' · '+fieldNames[fields.indexOf(field)]+'</p>'+ (valid.length?valid.map(r=>'<div class="barrow"><span>'+esc(modeNames[r.method]||r.method)+'</span><div class="track"><div class="fill" style="width:'+(max?Number(r[field])/max*100:0)+'%"></div></div><span>'+number(r[field])+'</span></div>').join(''):'<div class="empty">No values available for this metric.</div>');
}
function methodology(){
let items=[
['MuSiQue-Ans','Answerable multi-hop questions include candidate paragraphs and, for labeled splits, supporting paragraph annotations. The official test sample has no gold labels.'],
['Sentence Transformers','The configured all-MiniLM-L6-v2 revision encodes questions and paragraphs into normalized vectors. Cached vectors support CPU cosine retrieval.'],
['BM25','Lexical scores use rank-bm25 with k1 = 1.5 and b = 0.75. Hybrid anchors combine min-max normalized semantic, lexical and community scores with weights 0.55, 0.30 and 0.15.'],
['spaCy & NetworkX','The en_core_web_sm model extracts configured entity types. NetworkX stores paragraph membership, co-occurrence, shared-entity and semantic relations. Louvain partitions the entity graph.'],
['Candidate-restricted traversal','GraphFrontier considers only paragraphs belonging to the current question. Depth, hub degree and a confidence-dependent semantic threshold constrain expansion.'],
['Gymnasium & PPO','GraphRetrievalEnv exposes bounded, gold-free features. Stable-Baselines3 PPO predicts STOP (0) or EXPAND (1). Each successful expansion adds one paragraph.'],
['Reward function','Training uses F-beta potential shaping, terminal evidence quality and a sufficiency bonus. The full variant penalizes operations, added paragraphs, irrelevant evidence, tokens and traversal. Gold labels remain outside policy observations.'],
['Evaluation','Evidence precision, recall and F1 compare retrieved paragraph IDs with gold supporting IDs. The reported objective subtracts 0.02 per expansion from F1. The extractive answer provider is a debugging heuristic.']];
return title('Research notes','Methodology','Implementation details from the project configurations and source modules.')+
items.map(([h,p],i)=>'<article class="panel article"><div class="eyebrow">0'+(i+1)+'</div><h2 class="spacer">'+h+'</h2><p>'+p+'</p></article>').join('');
}
function statusPage(){
let d=statusData;if(!d)return title('Environment','System status','Loading component status…');
const row=x=>'<div class="statusrow"><div>'+esc(x.name)+'<small>'+esc(x.detail)+'</small></div><span class="badge '+x.state.toLowerCase()+'">'+x.state+'</span></div>';
return title('Environment','System status','Local artifact and dependency checks. File presence is checked without loading models.')+
'<section class="panel"><h2>Runtime</h2>'+d.components.map(row).join('')+'</section>'+
head('Dataset artifacts',esc(d.note))+ '<div class="two">'+d.splits.map(s=>'<section class="panel"><h3>'+esc(s.id)+'</h3>'+s.items.map(row).join('')+'</section>').join('')+'</div>'+
head('Setup guide')+'<div class="panel"><p>From the repository root, install dependencies and prepare the dataset artifacts in a fresh workspace. The website never downloads models or starts training.</p><pre class="mono">python -m pip install -r requirements.txt\npython main.py download\npython main.py preprocess\npython main.py embed --split all\npython main.py build-graph --split all</pre><p>Install the spaCy model first. See README for CPU installation and optional PPO training. Refresh after preparing artifacts.</p><div class="actions"><button class="secondary" id="refresh">Refresh status</button></div></div>';
}
function graphPage(){
if(!graphRun&&lastRun)graphRun=lastRun;
return title('Graph inspection','Knowledge graph explorer','Inspect the actual paragraph and entity neighborhood for the latest retrieved question.')+
(graphRun?'<div class="panel"><div class="eyebrow">Question subgraph</div><p>'+esc(graphRun.question)+'</p><div class="actions"><button class="secondary" id="zoomIn">＋ Zoom</button><button class="secondary" id="zoomOut">− Zoom</button><button class="secondary" id="resetGraph">Reset view</button><label class="chip"><input type="checkbox" id="allGraph"> Show full subgraph</label></div><div class="graphbox spacer" id="graphbox"><svg viewBox="0 0 800 460" id="graphsvg" aria-label="Interactive question graph"><g id="graphLayer"></g></svg></div><p class="small">Cyan · paragraph &nbsp; Violet · entity &nbsp; Gold outline · retrieved evidence. Dashed gold lines · traversal links. Drag the canvas to pan. Select a node for details.</p></div><div class="panel spacer" id="nodeDetail">Select a node to inspect its relationships.</div>':'<div class="empty">No graph loaded. Run a retrieval to inspect its actual question subgraph.<div class="actions" style="justify-content:center"><button class="primary" data-go="demo">Open demo</button></div></div>');
}
function bindGraph(){
if(!graphRun||!$('#graphsvg'))return;
const data=graphRun.graph,svg=$('#graphsvg'),layer=$('#graphLayer');
let scale=1,tx=0,ty=0,drag=null,moved=false,selected=null,positions={};
const retrieved=new Set(graphRun.evidence.map(p=>'p:'+p.id));
const byId=Object.fromEntries(data.nodes.map(n=>[n.id,n]));
function transform(){layer.setAttribute('transform','translate('+tx+' '+ty+') translate(400 230) scale('+scale+') translate(-400 -230)')}
function zoom(f){scale=Math.min(5,Math.max(.4,scale*f));transform()}
function draw(){
  const all=$('#allGraph').checked;
  const visible=new Set(data.nodes.filter(n=>n.kind==='paragraph').map(n=>n.id));
  if(all)data.nodes.forEach(n=>visible.add(n.id));
  else data.edges.forEach(e=>{
    if(retrieved.has(e.source)||e.source===selected)visible.add(e.target);
    if(retrieved.has(e.target)||e.target===selected)visible.add(e.source);
  });
  const nodes=data.nodes.filter(n=>visible.has(n.id)),ps=nodes.filter(n=>n.kind==='paragraph'),es=nodes.filter(n=>n.kind==='entity');
  positions={};
  function place(list,rx,ry,offset){list.forEach((n,i)=>{let a=2*Math.PI*i/Math.max(1,list.length)+offset;positions[n.id]=[400+rx*Math.cos(a),230+ry*Math.sin(a)]})}
  place(ps,170,130,0);place(es,335,190,.2);
  let edges=data.edges.filter(e=>visible.has(e.source)&&visible.has(e.target)).filter(e=>
    all||e.source===selected||e.target===selected||
    (e.source.startsWith('p:')&&e.target.startsWith('p:'))||
    retrieved.has(e.source)||retrieved.has(e.target));
  let lines=edges.map(e=>{let a=positions[e.source],b=positions[e.target],highlight=e.source===selected||e.target===selected;
    return '<line x1="'+a[0]+'" y1="'+a[1]+'" x2="'+b[0]+'" y2="'+b[1]+'" stroke="'+(highlight?'#ab94ff':'#405471')+'" stroke-width="'+(highlight?2.2:1)+'" opacity="'+(highlight?1:.65)+'"/>'}).join('');
  let traversal=graphRun.actions.filter(a=>a.parent&&a.paragraph_id).map(a=>{
    let p=positions['p:'+a.parent],q=positions['p:'+a.paragraph_id];return p&&q?'<line x1="'+p[0]+'" y1="'+p[1]+'" x2="'+q[0]+'" y2="'+q[1]+'" stroke="#f2c078" stroke-width="2.5" stroke-dasharray="6 4"/>':''
  }).join('');
  layer.innerHTML=lines+traversal+nodes.map(n=>{
    let [x,y]=positions[n.id],label=n.label,show=n.kind==='paragraph'||n.id===selected;
    return '<g data-node="'+esc(n.id)+'" tabindex="0" role="button" aria-label="'+esc(label)+'"><title>'+esc(label)+'</title><circle cx="'+x+'" cy="'+y+'" r="'+(n.kind==='paragraph'?7:5)+'" fill="'+(n.kind==='paragraph'?'#58dfec':'#ab94ff')+'" stroke="'+(retrieved.has(n.id)?'#f2c078':n.id===selected?'#ffffff':'#182438')+'" stroke-width="2"/>'+(show?'<text x="'+(x+10)+'" y="'+(y+4)+'" fill="#c0cde2" font-size="10">'+esc(String(label).slice(0,23))+'</text>':'')+'</g>'
  }).join('');
  transform();
}
function selectNode(id){
  const n=byId[id];if(!n)return;selected=id;
  let links=data.edges.filter(e=>e.source===id||e.target===id);
  $('#nodeDetail').innerHTML='<div class="eyebrow">'+esc(n.kind)+'</div><h2 class="spacer">'+esc(n.label)+'</h2><p>'+links.length+' connected nodes</p>'+links.map(e=>'<div class="statusrow"><span>'+esc(byId[e.source===id?e.target:e.source]?.label)+'</span><span class="chip">'+esc(Object.keys(e.relations).join(', '))+'</span></div>').join('');
  draw();
}
$('#allGraph').onchange=draw;
$('#zoomIn').onclick=()=>zoom(1.3);$('#zoomOut').onclick=()=>zoom(1/1.3);$('#resetGraph').onclick=()=>{scale=1;tx=ty=0;selected=null;draw()};
svg.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,tx,ty,node:e.target.closest('[data-node]')?.dataset.node};moved=false;svg.setPointerCapture(e.pointerId)});
svg.addEventListener('pointermove',e=>{if(!drag)return;let dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)>4)moved=true;if(moved){let rect=svg.getBoundingClientRect(),factor=Math.max(800/rect.width,460/rect.height);tx=drag.tx+dx*factor;ty=drag.ty+dy*factor;transform()}});
svg.addEventListener('pointerup',()=>{if(drag&&!moved&&drag.node)selectNode(drag.node);drag=null});
svg.addEventListener('pointercancel',()=>drag=null);
svg.addEventListener('wheel',e=>{e.preventDefault();zoom(e.deltaY<0?1.12:1/1.12)},{passive:false});
svg.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){let n=e.target.closest('[data-node]');if(n){e.preventDefault();selectNode(n.dataset.node)}}});
draw();
}

function render(){
nav();$('#crumb').textContent=names[ids.indexOf(page)];
let views={overview,demo,workflow,compare:comparison,graph:graphPage,method:methodology,status:statusPage};
$('#content').innerHTML=views[page]();
if(page==='demo')bindDemo();
if(page==='compare'){$('#chartMetric').onchange=drawChart;$('#chartSource').onchange=drawChart;drawChart()}
if(page==='graph')bindGraph();
if(page==='status'&&$('#refresh'))$('#refresh').onclick=refresh;
}
document.addEventListener('click',e=>{
let g=e.target.closest('[data-go]');if(g){go(g.dataset.go);return}
let s=e.target.closest('[data-stage]');if(s){selectedStage=Number(s.dataset.stage);if(page!=='workflow')go('workflow');else render();return}
if(e.target.closest('#openGraph')){graphRun=lastRun;go('graph')}
});
async function refresh(){
try{[statusData,reportData]=await Promise.all([api('/api/status'),api('/api/report')]);if(['status','compare'].includes(page))render()}
catch(e){$('#content').innerHTML='<div class="notice error">Could not load local backend: '+esc(e.message)+'</div>'}
}
page=ids.includes(location.hash.slice(1))?location.hash.slice(1):'overview';render();refresh();
