import dotenv from 'dotenv';
dotenv.config({path:[new URL('.env',import.meta.url).pathname,new URL('../.env',import.meta.url).pathname],quiet:true});
import fs from 'node:fs';
import path from 'node:path';
import {randomUUID} from 'node:crypto';
import {audit, ROOT} from './auditor.mjs';
import {estimateCost} from './cost.mjs';

const [input] = process.argv.slice(2);
if (!input || process.argv.length !== 3) {
 console.error('Usage: node cli.mjs WORKSPACE');
 process.exit(1);
}
const workspace=path.resolve(input);
for(const file of ['trace.json','native-prefixes.jsonl'])fs.accessSync(path.join(workspace,file),fs.constants.R_OK);
const job = {id:randomUUID(),workspace,status:'queued',created_at:new Date().toISOString()};
const dir = path.join(ROOT,'runs',job.id);
fs.mkdirSync(dir,{recursive:true});
const save = () => fs.writeFileSync(path.join(dir,'job.json'),JSON.stringify(job,null,2));
save();
console.error(`Run: ${dir}`);
const stop=()=>job.abort?.();
process.once('SIGINT',stop);process.once('SIGTERM',stop);
try {
 await audit(job);
} catch (error) {
 job.status='failed';job.error=error.message;process.exitCode=1;
} finally {
 process.removeListener('SIGINT',stop);process.removeListener('SIGTERM',stop);
 job.finished_at=new Date().toISOString();job.cost=estimateCost(job);save();
}
console.log(JSON.stringify(job,null,2));
