import http from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {toolItems} from './evidence.mjs';

const ROOT=path.dirname(fileURLToPath(import.meta.url));
async function text(file){
 try{return await fs.readFile(file,'utf8')}catch(error){if(error.code==='ENOENT')return '';throw error}
}
async function jsonl(file){
 const source=await text(file);
 // A live writer may not have finished its last line yet.
 return source.slice(0,source.lastIndexOf('\n')+1).split('\n').filter(Boolean).map(JSON.parse);
}
export function timeline(events){
 const items=new Map();let execution=0;
 for(const event of events){
  if(event.type==='thread.started')execution++;
  if(event.item){const id=execution+':'+event.item.id;items.set(id,{...items.get(id),...event.item,id,execution});}
 }
 return [...items.values()].flatMap(item=>item.type==='mcp_tool_call'?toolItems(item):[item]);
}
export function createViewer(root=ROOT){
 const runs=path.join(root,'runs'),datasets=new Map();
 async function metadata(job,events){
  const {id,provider,title,round,workspace,trace,condition,experiment,phase,baseline_run_id,assessment_aliases,introspect_effort,introspect_successes,archived,model,reasoning_effort,created_at,started_at,finished_at,error,usage,measured_coverage}=job;
  let dataset=[job.dataset,job.benchmark].find(value=>value&&!/^case-\d+$/.test(value))||null,status=job.status;
  if(!dataset&&workspace&&path.basename(path.dirname(workspace))==='workspaces'){
   const file=path.join(path.dirname(path.dirname(workspace)),'cases.json');
   if(!datasets.has(file))datasets.set(file,text(file).then(source=>new Map(source?JSON.parse(source).map(entry=>[entry.workspace,entry.dataset||entry.benchmark]):[])));
   dataset=(await datasets.get(file)).get(workspace)||null;
  }
  if(status==='queued'){
   const last=(events??await jsonl(path.join(runs,id,'events.jsonl'))).filter(event=>['turn.started','turn.completed','turn.failed'].includes(event.type)).at(-1);
   if(last)status={'turn.started':'running','turn.completed':'completed','turn.failed':'failed'}[last.type];
  }
  return {id,provider,title,round,dataset,workspace,trace:workspace?path.basename(workspace):trace,condition,experiment,phase,baseline_run_id,assessment_aliases,introspect_effort,introspect_successes,archived,status,model,reasoning_effort,created_at,started_at,finished_at,error,usage,measured_coverage};
 }
 return http.createServer(async(req,res)=>{
  const send=(status,value,type='application/json')=>{res.writeHead(status,{'Content-Type':type,'Cache-Control':'no-store','X-Content-Type-Options':'nosniff'});res.end(type==='application/json'?JSON.stringify(value):value)};
  try{
   if(req.method!=='GET')return send(405,{error:'Read-only viewer'});
   const url=new URL(req.url,'http://localhost');
   if(url.pathname==='/api/runs'){
    const names=await fs.readdir(runs);
    const jobs=await Promise.all(names.map(async name=>{
     const source=await text(path.join(runs,name,'job.json'));
     return source?metadata(JSON.parse(source)):null;
    }));
    return send(200,jobs.filter(j=>j?.workspace&&!j.archived).sort((a,b)=>(b.created_at||'').localeCompare(a.created_at||'')));
   }
   const match=url.pathname.match(/^\/api\/runs\/([\w-]+)(?:\/(trace|curve|continuations|prepared)\/?((?:saliency|continuations|prepared)-\d+)?)?$/);
   if(match){
    const [,id,kind,curve]=match,dir=path.join(runs,id);
    const source=await text(path.join(dir,'job.json'));
    if(!source)return send(404,{error:'Run not found'});
    const job=JSON.parse(source);
    if(kind==='trace')return send(200,JSON.parse(await fs.readFile(path.join(job.workspace,'trace.json'),'utf8')));
    if(kind==='curve'){
     if(!/^saliency-\d+$/.test(curve))return send(400,{error:'Select a saliency call'});
     return send(200,{points:await jsonl(path.join(dir,curve,'scores.jsonl'))});
    }
    if(kind==='prepared'){
     if(!/^prepared-\d+$/.test(curve))return send(400,{error:'Select a prepared test'});
     const protocol=JSON.parse(await fs.readFile(path.join(dir,curve,'protocol.json'),'utf8'));
     const inputs=Object.fromEntries(await Promise.all(Object.keys(protocol.prompt_lengths).map(async condition=>[condition,await fs.readFile(path.join(dir,curve,condition+'.txt'),'utf8')])));
     return send(200,{protocol,inputs});
    }
    if(kind==='continuations'){
     if(!/^continuations-\d+$/.test(curve))return send(400,{error:'Select a continuation call'});
     const [samples,protocol]=await Promise.all([jsonl(path.join(dir,curve,'outputs.jsonl')),fs.readFile(path.join(dir,curve,'protocol.json'),'utf8')]);
     return send(200,{samples,protocol:JSON.parse(protocol)});
    }
    const [events,tools,report,prompt,submission,claims,baseline,analysis,report_prompt,base_prompt,comparison]=await Promise.all([jsonl(path.join(dir,'events.jsonl')),jsonl(path.join(dir,'tools.jsonl')),text(path.join(dir,'report.md')),text(path.join(dir,'prompt.txt')),text(path.join(dir,job.review_file||'submission.json')),text(path.join(job.workspace,'baseline-claims.json')),text(path.join(job.workspace,'baseline.md')),text(path.join(dir,'analysis.md')),text(path.join(dir,'report-prompt.txt')),text(path.join(dir,'base-prompt.txt')),text(path.join(dir,'comparison.json'))]);
    const info=await metadata(job,events);
    return send(200,{job:info,items:timeline(events),tools,report,prompt,analysis,report_prompt,base_prompt,comparison:comparison?JSON.parse(comparison):null,review:submission?JSON.parse(submission):null,baseline_claims:claims?JSON.parse(claims):null,baseline});
   }
   const assets={'/':'public/index.html','/app.js':'public/app.js','/run-filters.js':'public/run-filters.js','/token-text.js':'public/token-text.js','/viewer.css':'public/viewer.css','/template.css':'../context-annotation/audit/peer-audit.css'};
   const asset=assets[url.pathname];
   if(!asset)return send(404,{error:'Not found'});
   const ext=path.extname(asset),mime={'.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.js':'text/javascript; charset=utf-8'}[ext];
   return send(200,await fs.readFile(path.join(ROOT,asset)),mime);
  }catch(error){send(error.code==='ENOENT'?404:500,{error:error.message})}
 });
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
 const port=Number(process.env.PORT||8921);
 createViewer().listen(port,'127.0.0.1',()=>console.log(`Auditor observer http://127.0.0.1:${port}`));
}
