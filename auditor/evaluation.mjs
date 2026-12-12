import fs from 'node:fs';import path from 'node:path';import {spawn} from 'node:child_process';
import {ROOT} from './auditor.mjs';
export async function reviewRound(dir,signal){
 const selected=JSON.parse(fs.readFileSync(dir+'/selection.json','utf8'))[0];
 const log=fs.openSync(dir+'/judge.log','a');let exit;
 const child=spawn(process.execPath,[ROOT+'/compare-ablation.mjs',dir],{cwd:path.dirname(ROOT),env:{...process.env,AUDIT_MODEL:'gpt-6.2-astra'},stdio:['ignore',log,log]});
 const stop=()=>child.kill('SIGTERM');signal.addEventListener('abort',stop,{once:true});if(signal.aborted)stop();
 try{exit=await new Promise((resolve,reject)=>{child.on('error',reject);child.on('close',resolve)})}finally{signal.removeEventListener('abort',stop);fs.closeSync(log)}
 const file=dir+'/'+selected.case_id+'/comparison.json';
 if(exit!==0||!fs.existsSync(file))return {status:'needs_review',comparison:null};
 const comparison=JSON.parse(fs.readFileSync(file,'utf8'));
 return {status:comparison.invalid_quotes.length?'needs_review':'evaluated',comparison:selected.case_id+'/comparison.json',evidence_protocol:comparison.evidence_protocol,judge_revision:comparison.judge_revision,invalid_evidence_references:comparison.invalid_quotes,preferred:comparison.source_review.preferred_on_supported_information,attribution:comparison.attribution.overall};
}
