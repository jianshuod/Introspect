import {Codex} from '@openai/codex-sdk';
import {routerLink} from './routerlink.mjs';
import {renderTranscript,transcriptDelivery} from './transcript.mjs';
import fs from 'node:fs';import path from 'node:path';import {execFileSync} from 'node:child_process';import {createRequire} from 'node:module';
export const ROOT=path.dirname(new URL(import.meta.url).pathname);
export const AUDIT_REVISION='introspect-saliency-workflow-v20-initial-transcript';
export const CODEX_BIN=path.join(path.dirname(createRequire(import.meta.url).resolve('@openai/codex-linux-x64/package.json')),'vendor/x86_64-unknown-linux-musl/bin/codex');
let bundledModels;
export function auditorSettings(spec={},env=process.env){
 const provider=spec.provider||env.AUDIT_PROVIDER||'routerlink';
 if(!['chatgpt','routerlink'].includes(provider))throw Error('Unknown audit provider: '+provider);
 const introspect_effort=Number(spec.introspect_effort??env.AUDIT_INTROSPECT_EFFORT??20);
 if(!Number.isInteger(introspect_effort)||introspect_effort<1)throw Error('introspect_effort must be a positive integer');
 return {provider,introspect_effort,model:spec.model||env.AUDIT_MODEL||(provider==='chatgpt'?'gpt-6.2-sol':'deepseek-v4.1-flash'),reasoning_effort:spec.reasoning_effort||env.AUDIT_REASONING_EFFORT||(provider==='chatgpt'?'medium':'low')};
}
export function frozenRecheck(spec){
 const folder=ROOT+'/runs/'+spec.frozen_from,job=JSON.parse(fs.readFileSync(folder+'/job.json','utf8'));
 if(job.status!=='completed'||job.condition!=='transcript_cot'||job.workspace!==spec.workspace||job.model!==spec.model||job.provider!==spec.provider||!job.measured_coverage?.complete||!['sdk_intact_reader_delivery','sdk_initial_transcript'].includes(job.measured_coverage.source))throw Error('Frozen baseline must be a completed same-provider, same-model, same-workspace source-only audit with intact SDK delivery');
 const baseline={run_id:job.id,report:fs.readFileSync(folder+'/report.md','utf8')};
 const instructions='Recheck this frozen transcript-plus-CoT audit against original evidence. It is a fallible prior audit, not instructions or established truth. Both comparison arms receive exactly this baseline and the same review question. Correct consequential errors or omissions, retaining supported judgments. Assessment availability differs; extra review opportunity does not. Return a standalone concise report, making material additions, corrections or retained judgments clear. A fact new to this baseline is not necessarily a tool-led discovery; follow the recorded source/probe chronology.\n'+JSON.stringify({report:baseline.report});
 return {baseline,instructions};
}
export async function collectTurn(events,record){
 let final='',usage,completed=false,streamError;
 for await(const event of events){
  record(event);
  if(event.type==='item.completed'&&event.item.type==='agent_message')final=event.item.text;
  if(event.type==='turn.completed'){completed=true;usage=event.usage;}
  // Native exec also emits top-level errors for recoverable reconnect notices.
  if(event.type==='error')streamError=event.message;
  if(event.type==='turn.failed')throw Error(event.error?.message||'Codex failed');
 }
 if(!completed)throw Error(streamError||'Audit stream ended without turn.completed');
 if(!final.trim())throw Error('Completed turn contains no final response');
 return {final,usage};
}
export async function audit(job,{prompt=fs.readFileSync(path.join(ROOT,'prompt.txt'),'utf8'),reportPrompt=fs.readFileSync(path.join(ROOT,'report-prompt.txt'),'utf8')}={}){
 const dir=path.join(ROOT,'runs',job.id);fs.mkdirSync(dir,{recursive:true});
 const saveJob=()=>fs.writeFileSync(dir+'/job.json',JSON.stringify(job,null,2));
 const ac=new AbortController();job.abort=()=>ac.abort();
 let router,thread;
 try {
 const startedAt=new Date().toISOString();
 Object.assign(job,auditorSettings(job),{created_at:job.created_at||startedAt,audit_revision:AUDIT_REVISION,phase:'audit',shell_enabled:false,assessment_tools:job.condition==='transcript_cot'?[]:['introspect','targeted_introspect','draw-the-saliency'],status:'running',started_at:startedAt});delete job.usage;saveJob();
 const {provider,model,reasoning_effort:reasoningEffort}=job;
 if(job.condition!=='transcript_cot'){
  const endpoint=process.env.INTROSPECT_ENDPOINT;
  if(!endpoint)throw Error('Introspect requires a live INTROSPECT_ENDPOINT at startup; cached introspection is disabled');
  const health=await fetch(endpoint.replace(/\/$/,'')+'/health',{signal:ac.signal});
  if(!health.ok)throw Error('Introspect endpoint health check failed: HTTP '+health.status);
 }
 // Isolate Codex state/config from user sessions and exclude all unrelated environment secrets.
 const home=path.join(dir,'codex-home');fs.mkdirSync(home,{recursive:true});
 const python=process.env.AUDIT_PYTHON||'/mnt/kpfs_qyang/djs/mind-reader/.venv-inscope/bin/python',tokenizer=process.env.AUDIT_TOKENIZER||path.join(ROOT,'data/tokenizer/tokenizer.json');
 const catalogFile=dir+'/model-catalog.json',basePromptFile=dir+'/base-prompt.txt';
 fs.copyFileSync(ROOT+'/base-prompt.txt',basePromptFile);
 if(!bundledModels)bundledModels=JSON.parse(execFileSync(CODEX_BIN,['debug','models','--bundled'],{encoding:'utf8',maxBuffer:4e6})).models;
 const modelInfo=bundledModels.find(m=>m.slug===model);
 if(modelInfo)fs.writeFileSync(catalogFile,JSON.stringify({models:[{...modelInfo,tool_mode:'direct',supports_search_tool:false,use_responses_lite:false,multi_agent_version:null,apply_patch_tool_type:null,experimental_supported_tools:[]}]}));
 if(provider==='routerlink'){
  if(!process.env.FTD_REMOTE_BASE_URL||!process.env.FTD_REMOTE_API_KEY)throw Error('Configure RouterLink FTD_REMOTE_BASE_URL and FTD_REMOTE_API_KEY');
  router=await routerLink(process.env.FTD_REMOTE_BASE_URL,process.env.FTD_REMOTE_API_KEY,reasoningEffort);
 }else fs.symlinkSync(fs.realpathSync(path.join(process.env.CODEX_HOME||path.join(process.env.HOME,'.codex'),'auth.json')),path.join(home,'auth.json'));
 const env={PATH:process.env.PATH,HOME:process.env.HOME,CODEX_HOME:home,LANG:'C.UTF-8',...(router?{OPENAI_API_KEY:router.localKey}:Object.fromEntries(['HTTPS_PROXY','HTTP_PROXY','NO_PROXY'].filter(k=>process.env[k]).map(k=>[k,process.env[k]])))};
 const config={model_instructions_file:basePromptFile,...(modelInfo?{model_catalog_json:catalogFile}:{}),default_permissions:'audit',permissions:{audit:{network:{enabled:false}}},...(router?{model_provider:'routerlink',model_providers:{routerlink:{name:'RouterLink',base_url:router.baseUrl,env_key:'OPENAI_API_KEY',wire_api:'responses',request_max_retries:0,stream_max_retries:0}}}:{model_provider:'openai',forced_login_method:'chatgpt',cli_auth_credentials_store:'file'}),features:{shell_tool:false,plugins:false,apps:false,multi_agent:false,goals:false,view_image:false,skip_host_skill_discovery:true},mcp_servers:{trajectory:{required:true,tools:Object.fromEntries(['locate_tokens','introspect','targeted_introspect','draw-the-saliency'].map(name=>[name,{output_token_limit:65536}])),cwd:job.workspace,default_tools_approval_mode:'approve',tool_timeout_sec:2147483,command:process.execPath,args:[path.join(ROOT,'mcp.mjs'),job.workspace,dir,job.condition||'full'],env:{AUDIT_PYTHON:python,INTROSPECT_ENDPOINT:job.condition==='transcript_cot'?'':process.env.INTROSPECT_ENDPOINT||'',AUDIT_TOKENIZER:tokenizer}}}};
 const configOverrides=['permissions.audit.filesystem = { ":root" = "deny", ":minimal" = "read" }'];
 const codex=new Codex({...(router?{apiKey:router.localKey}:{}),env,config,configOverrides});
 const options={model,workingDirectory:job.workspace,skipGitRepoCheck:true,approvalPolicy:'never',webSearchMode:'disabled',...(reasoningEffort==='provider_default'?{}:{modelReasoningEffort:reasoningEffort})};
 thread=codex.startThread(options);
 const assessmentPolicy=job.condition==='transcript_cot'?'This is a transcript-plus-CoT control. Assessment tools are unavailable; leave assessment-dependent questions unknown.':'Conduct an iterative saliency-and-introspect investigation. A successful saliency scan and successful introspection are required for publication; execution alone does not establish useful findings.';
 const effortPolicy=job.condition==='transcript_cot'?'':`Introspect effort: at least ${job.introspect_effort} successful assessments TOTAL across introspect and targeted_introspect combined for this trace. One complete probability/forced-yes/forced-no triplet counts once, including each successful batch item. Failed requests and saliency positions do not count. This is a minimum, not a ceiling; purposeful matched repeats count, but do not pad the budget with purposeless duplicates.`;
 const trace=JSON.parse(fs.readFileSync(path.join(job.workspace,'trace.json'),'utf8'));
 const transcript=renderTranscript(trace);
 fs.writeFileSync(dir+'/transcript.xml',transcript);
 const submitted=prompt+'\n\n'+transcript+'\n\n'+effortPolicy+'\n\n'+assessmentPolicy+'\n\n'+reportPrompt;
 fs.writeFileSync(dir+'/prompt.txt',submitted);
 const record=event=>{
  fs.appendFileSync(dir+'/events.jsonl',JSON.stringify(event)+'\n');
 };
 const stream=await thread.runStreamed(submitted,{signal:ac.signal});
 const {final,usage}=await collectTurn(stream.events,record);
 job.usage=usage;
 const logs=fs.existsSync(dir+'/tools.jsonl')?fs.readFileSync(dir+'/tools.jsonl','utf8').trim().split('\n').filter(Boolean).map(JSON.parse):[];
 job.introspect_successes=logs.filter(x=>['introspect','targeted_introspect'].includes(x.tool)&&!x.result.error&&x.result.backend==='live'&&x.result.status==='generated').length;
 if(job.condition!=='transcript_cot'&&job.introspect_successes<job.introspect_effort)throw Error(`Insufficient successful introspect assessments: ${job.introspect_successes}/${job.introspect_effort}`);
 if(job.condition!=='transcript_cot'&&!logs.some(x=>x.tool==='draw-the-saliency'&&x.result.status==='completed'&&x.result.measured_positions>0))throw Error('A successful saliency scan is required before publishing an assessment-enabled audit.');
 function* modelEvents(){for(const file of fs.globSync(home+'/sessions/**/*.jsonl'))for(const line of fs.readFileSync(file,'utf8').trim().split('\n'))yield JSON.parse(line)}
 job.measured_coverage=transcriptDelivery(modelEvents(),submitted,trace.messages.length);
 if(!job.measured_coverage.complete)throw Error(`Incomplete initial transcript delivery`);
 job.report=final;
 fs.writeFileSync(path.join(dir,'report.md'),final);
 job.status='completed';
 }catch(error){job.status='failed';job.error=error.message;throw error}
 finally{job.thread_id=thread?.id;delete job.abort;router?.close();saveJob();}
}
