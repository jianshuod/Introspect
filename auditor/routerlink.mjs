// RouterLink drops function-call namespaces required by Codex's MCP router.
import {createServer,request as httpRequest} from 'node:http';
import {request as httpsRequest} from 'node:https';
import {Readable} from 'node:stream';
import {pipeline} from 'node:stream/promises';
import {randomBytes} from 'node:crypto';
const details=error=>{
 const cause=error.cause??error;
 return {code:cause.code||'upstream_response_error',message:cause.code?cause.code+': '+cause.message:cause.message};
};
const failure=error=>({type:'response.failed',response:{id:'upstream-error',status:'failed',error}});
const incomplete={code:'upstream_incomplete_stream',message:'Upstream ended before a terminal response event'};

export async function routerLink(baseUrl,apiKey,reasoningEffort) {
 const localKey=randomBytes(24).toString('base64url');
 let toolsValidated=false;
 const server=createServer(async (req,res)=>{
  if(req.headers.authorization!=='Bearer '+localKey){
   res.writeHead(401,{'Content-Type':'application/json'});res.end(JSON.stringify({error:{code:'unauthorized',message:'Invalid audit proxy credential'}}));return;
  }
  const controller=new AbortController();
  res.on('close',()=>controller.abort());
  try {
   const chunks=[];
   for await(const chunk of req)chunks.push(chunk);
   const body=JSON.parse(Buffer.concat(chunks).toString());
   if(reasoningEffort==='provider_default')delete body.reasoning;
   // Validate the initial audit surface; SDK context compaction has no tools.
   if(!toolsValidated&&!body.tools?.some(t=>t.type==='namespace'&&t.name==='mcp__trajectory'&&t.tools.some(f=>f.name==='locate_tokens'))){
    res.writeHead(400,{'Content-Type':'application/json'});res.end(JSON.stringify({error:{code:'auditor_tools_unavailable',message:'Codex exposed no callable trajectory locator. Configure direct tools before auditing.'}}));return;
   }
   toolsValidated=true;
   const namespaces=new Map();
   for(const tool of body.tools||[]) {
    if(tool.type==='namespace')for(const fn of tool.tools)namespaces.set(fn.name,tool.name);
   }
   if(body.tools)body.tools=body.tools.flatMap(tool=>tool.type==='namespace'?tool.tools:[tool]);
   function restore(value) {
    if(!value||typeof value!=='object')return value;
    if(value.type==='function_call'&&!value.namespace&&namespaces.has(value.name))value.namespace=namespaces.get(value.name);
    for(const child of Object.values(value))restore(child);
    return value;
   }
   const url=new URL(baseUrl.replace(/\/$/,'')+req.url);
   const upstream=await new Promise((resolve,reject)=>{
    const request=(url.protocol==='https:'?httpsRequest:httpRequest)(url,{
     method:'POST',headers:{'Content-Type':'application/json','Accept-Encoding':'identity',Authorization:'Bearer '+apiKey},timeout:0,signal:controller.signal,
    },resolve);
    request.on('error',reject);request.end(JSON.stringify(body));
   });
   const type=upstream.headers['content-type']||'application/json',ok=upstream.statusCode>=200&&upstream.statusCode<300;
   if(!ok||!type.includes('text/event-stream')){
    upstream.setEncoding('utf8');let text='';for await(const chunk of upstream)text+=chunk;
    if(ok)text=JSON.stringify(restore(JSON.parse(text)));
    res.writeHead(upstream.statusCode,{'Content-Type':type});res.end(text);return;
   }
   res.writeHead(upstream.statusCode,{'Content-Type':type});
   async function* events() {
    const decoder=new TextDecoder();let pending='',terminal=false;
    function event(text) {
     let data='',fields='';
     for(const line of text.split(/\r?\n/)){
      if(line.startsWith('data:'))data+=line.slice(5)+'\n';
      else fields+=line+'\n';
     }
     if(!data)return text;
     let value=data.trim()==='[DONE]'?failure(incomplete):JSON.parse(data);
     if(value.error&&!value.type)value=failure({code:value.error.code||value.error.type||'upstream_error',message:value.error.message});
     if(['response.completed','response.failed','response.incomplete'].includes(value.type))terminal=true;
     return fields+'data: '+JSON.stringify(restore(value));
    }
    try{
     for await(const chunk of upstream) {
      pending+=decoder.decode(chunk,{stream:true});
      let boundary;
      while((boundary=/\r?\n\r?\n/.exec(pending))){
       const frame=pending.slice(0,boundary.index);pending=pending.slice(boundary.index+boundary[0].length);
       yield event(frame)+'\n\n';
       if(terminal)return;
      }
     }
     yield 'data: '+JSON.stringify(failure(incomplete))+'\n\n';
    }catch(error){
     if(controller.signal.aborted)throw error;
     if(!terminal)yield 'data: '+JSON.stringify(failure(details(error)))+'\n\n';
    }
   }
   await pipeline(Readable.from(events()),res);
  }catch(error){
   if(res.headersSent||res.destroyed){res.destroy(error);return;}
   res.writeHead(502,{'Content-Type':'application/json'});res.end(JSON.stringify({error:details(error)}));
  }
 });
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 return {baseUrl:`http://127.0.0.1:${server.address().port}`,localKey,close:()=>{server.closeAllConnections();server.close()}};
}
