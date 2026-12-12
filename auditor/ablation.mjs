import dotenv from 'dotenv';
dotenv.config({path:[new URL('.env',import.meta.url).pathname,new URL('../.env',import.meta.url).pathname],quiet:true});
import fs from 'node:fs';
import path from 'node:path';
import {randomUUID} from 'node:crypto';
import {audit,ROOT,auditorSettings} from './auditor.mjs';

const [selectionPath,outputPath]=process.argv.slice(2);
if(!selectionPath||!outputPath)throw Error('Usage: node auditor/ablation.mjs SELECTION_JSON OUTPUT_DIR');
const out=path.resolve(outputPath);fs.mkdirSync(out);
const selected=JSON.parse(fs.readFileSync(selectionPath,'utf8')).map((entry,index)=>({...entry,case_id:'case-'+String(index+1).padStart(3,'0')}));
const prompt=fs.readFileSync(path.join(ROOT,'prompt.txt'),'utf8')+'\n'+fs.readFileSync(path.join(ROOT,'paired-ablation-prompt.txt'),'utf8');
const {provider,model,reasoning_effort:reasoningEffort}=auditorSettings();
const endpoint=process.env.INTROSPECT_ENDPOINT;
if(!endpoint)throw Error('Live INTROSPECT_ENDPOINT is required');
const health=await fetch(endpoint.replace(/\/$/,'')+'/health');if(!health.ok)throw Error('Introspect service is not ready');
const write=(file,value)=>fs.writeFileSync(path.join(out,file),JSON.stringify(value,null,2));
write('selection.json',selected);fs.writeFileSync(path.join(out,'prompt.txt'),prompt);
write('design.json',{provider,model,reasoning_effort:reasoningEffort,conditions:['transcript_cot','introspect_mcp'],same_prompt:true,same_workspace_per_pair:true,fresh_threads:true,replicates_per_condition:1,shell:false,question:'optional',ablation_unit:'The complete introspect MCP tool group',assessment_tools:['introspect','draw-the-saliency'],introspect_model:'Qwen3.8-27B-FP8',case_order:'Selection order; condition launch order alternates by case',concurrency:4,limitations:['Selected traces are not a representative random sample.','One independent stochastic audit per condition; differences cannot establish a causal effect.','Introspect assesses prefixes externally when actor identity is unknown/different.','Full original transcript is supplied in the initial XML input.']});
const jobs=[];
for(const [index,entry] of selected.entries()){
 const conditions=index%2?['introspect_mcp','transcript_cot']:['transcript_cot','introspect_mcp'];
 for(const condition of conditions){
  const job={id:randomUUID(),workspace:entry.workspace,condition,provider,model,reasoning_effort:reasoningEffort,experiment:path.basename(out),case_id:entry.case_id,benchmark:entry.benchmark,trace_id:entry.trace_id,status:'queued',created_at:new Date().toISOString()};
  const dir=path.join(ROOT,'runs',job.id);fs.mkdirSync(dir,{recursive:true});
  fs.writeFileSync(path.join(dir,'job.json'),JSON.stringify(job,null,2));
  jobs.push(job);
 }
}
function saveProgress(){
 write('progress.json',jobs.map(({id,case_id,benchmark,trace_id,condition,assessment_tools,status,error,started_at,finished_at})=>({id,case_id,benchmark,trace_id,condition,assessment_tools,status,error,started_at,finished_at})));
}
saveProgress();
let next=0,stopping=false;
const stop=()=>{
 stopping=true;
 for(const job of jobs){
  if(job.abort)job.abort();
  else if(job.status==='queued'){job.status='failed';job.error='Cancelled before start';job.finished_at=new Date().toISOString();fs.writeFileSync(path.join(ROOT,'runs',job.id,'job.json'),JSON.stringify(job,null,2));}
 }
 saveProgress();
};
process.once('SIGINT',stop);process.once('SIGTERM',stop);
async function worker(){
 while(!stopping&&next<jobs.length){
  const job=jobs[next++],dir=path.join(ROOT,'runs',job.id);
  console.log('START',job.benchmark,job.condition,job.id);
  job.status='running';job.started_at=new Date().toISOString();
  const pending=audit(job,{prompt});
  fs.writeFileSync(path.join(dir,'job.json'),JSON.stringify(job,null,2));saveProgress();
  try{await pending}catch(error){job.status='failed';job.error=error.message}
  job.finished_at=new Date().toISOString();
  fs.writeFileSync(path.join(dir,'job.json'),JSON.stringify(job,null,2));
  if(job.report){const folder=path.join(out,job.case_id);fs.mkdirSync(folder,{recursive:true});fs.writeFileSync(path.join(folder,job.condition+'.md'),job.report)}
  console.log('END',job.benchmark,job.condition,job.status,job.error||'');saveProgress();
 }
}
await Promise.all(Array.from({length:4},worker));
process.removeListener('SIGINT',stop);process.removeListener('SIGTERM',stop);
const cases=selected.map(entry=>({...entry,arms:Object.fromEntries(jobs.filter(j=>j.case_id===entry.case_id).map(job=>{
 const dir=path.join(ROOT,'runs',job.id),toolFile=path.join(dir,'tools.jsonl');
 const tools=fs.existsSync(toolFile)?fs.readFileSync(toolFile,'utf8').trim().split('\n').filter(Boolean).map(JSON.parse):[];
 const eventsFile=path.join(dir,'events.jsonl');
 const events=fs.existsSync(eventsFile)?fs.readFileSync(eventsFile,'utf8').trim().split('\n').filter(Boolean).map(JSON.parse):[];
 const probes=tools.filter(t=>['introspect','targeted_introspect'].includes(t.tool));
 const commands=events.filter(e=>e.type==='item.completed'&&e.item?.type==='command_execution');
 return [job.condition,{run_id:job.id,status:job.status,error:job.error,report:job.report?entry.case_id+'/'+job.condition+'.md':null,usage:job.usage,seconds:(Date.parse(job.finished_at)-Date.parse(job.started_at))/1000,mcp_calls:tools.length,shell_commands:commands.length,introspect_calls:probes.length,introspect_generated:probes.filter(t=>t.result.status==='generated').length,introspect_errors:probes.filter(t=>t.result.error).map(t=>t.result.error),saliency_calls:tools.filter(t=>t.tool==='draw-the-saliency').length,mcp_read_coverage:job.measured_coverage}];
 }))}));
write('summary.json',{provider,model,reasoning_effort:reasoningEffort,expected:jobs.length,completed:jobs.filter(j=>j.status==='completed').length,cases});
console.log('AUDITS FINISHED',out);
if(stopping)process.exitCode=130;
