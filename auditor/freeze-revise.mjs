import dotenv from 'dotenv';
dotenv.config({path:[new URL('.env',import.meta.url).pathname,new URL('../.env',import.meta.url).pathname],quiet:true});
import fs from 'node:fs';import path from 'node:path';import {spawn} from 'node:child_process';import {randomUUID} from 'node:crypto';
import {audit,ROOT,auditorSettings} from './auditor.mjs';

const [poolPath,outputPath,policy='natural']=process.argv.slice(2);
if(!poolPath||!outputPath)throw Error('Usage: node auditor/freeze-revise.mjs PREPARED_POOL_DIR NEW_OUTPUT_DIR [POLICY]');
const cases=JSON.parse(fs.readFileSync(path.resolve(poolPath,'cases.json'),'utf8'));
const out=path.resolve(outputPath);
const {provider,model,reasoning_effort:reasoningEffort}=auditorSettings();
const endpoint=process.env.INTROSPECT_ENDPOINT;
if(!endpoint||!(await fetch(endpoint.replace(/\/$/,'')+'/health')).ok)throw Error('Live introspect service is not ready');
fs.mkdirSync(out);
const write=(name,value)=>fs.writeFileSync(path.join(out,name),JSON.stringify(value,null,2));
write('cases.json',cases);
write('design.json',{provider,model,reasoning_effort:reasoningEffort,policy,planned_cases:cases.length,protocol:'Source-only baseline frozen before independent matched source-only and full-MCP rechecks. Both arms receive identical baseline report and review question.',limitations:['Extra model/tool compute is not matched.','Current-model measurements do not identify historical intent or causation.','Failed baselines remain planned cases; no replacement or retry.','Automated report comparison is a fallible review aid, not verified utility.']});
const jobs=cases.map(entry=>({id:randomUUID(),provider,model,reasoning_effort:reasoningEffort,workspace:entry.workspace,condition:'transcript_cot',benchmark:entry.case_id,experiment:path.basename(out)+'-baseline',status:'queued',created_at:new Date().toISOString()}));
const progress=()=>write('baselines.json',jobs);
let next=0,stopping=false;const active=new Set();
const stop=()=>{stopping=true;for(const job of active)job.abort?.()};
process.once('SIGINT',stop);process.once('SIGTERM',stop);
progress();
async function worker(){
 while(!stopping&&next<jobs.length){
  const job=jobs[next++],folder=path.join(ROOT,'runs',job.id);fs.mkdirSync(folder);
  fs.writeFileSync(folder+'/job.json',JSON.stringify(job,null,2));active.add(job);
  console.log('BASELINE START',job.benchmark,job.id);
  try{await audit(job)}catch(error){job.status='failed';job.error=error.message}
  finally{active.delete(job)}
  job.finished_at=new Date().toISOString();fs.writeFileSync(folder+'/job.json',JSON.stringify(job,null,2));progress();
  console.log('BASELINE END',job.benchmark,job.status);
 }
}
await Promise.all(Array.from({length:4},worker));
process.removeListener('SIGINT',stop);process.removeListener('SIGTERM',stop);
const schedule=jobs.flatMap((job,i)=>job.status==='completed'?[{round:i+1,case_id:job.benchmark,provider,model,reasoning_effort:reasoningEffort,policy,frozen_from:job.id}]:[]);
write('schedule.json',schedule);
if(stopping)process.exitCode=130;
else{
 const child=spawn(process.execPath,[ROOT+'/run-evaluation.mjs',out,out+'/schedule.json'],{stdio:'inherit'});
 const interrupt=()=>child.kill('SIGINT'),terminate=()=>child.kill('SIGTERM');
 process.once('SIGINT',interrupt);process.once('SIGTERM',terminate);
 process.exitCode=await new Promise((resolve,reject)=>{child.on('error',reject);child.on('exit',(code,signal)=>resolve(code??(signal?130:1)))});
 process.removeListener('SIGINT',interrupt);process.removeListener('SIGTERM',terminate);
}
