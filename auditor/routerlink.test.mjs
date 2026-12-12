import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {routerLink} from './routerlink.mjs';

test('only the per-run client credential authorizes provider access',async()=>{
 let requests=0;
 const upstream=createServer(async(req,res)=>{for await(const _ of req){}requests++;res.setHeader('Content-Type','application/json');res.end('{}')});
 await new Promise(resolve=>upstream.listen(0,'127.0.0.1',resolve));
 const router=await routerLink('http://127.0.0.1:'+upstream.address().port,'provider-key');
 const body=JSON.stringify({tools:[{type:'namespace',name:'mcp__trajectory',tools:[{name:'locate_tokens'}]}]});
 try{
  for(const authorization of [undefined,'Bearer wrong']){
   const response=await fetch(router.baseUrl+'/responses',{method:'POST',headers:authorization?{Authorization:authorization}:{},body});
   assert.equal(response.status,401);assert.equal(requests,0);
  }
  const response=await fetch(router.baseUrl+'/responses',{method:'POST',headers:{Authorization:'Bearer '+router.localKey},body});
  assert.equal(response.status,200);await response.json();assert.equal(requests,1);
 }finally{router.close();upstream.close()}
});

test('restores namespaces in streamed tool calls across UTF-8 chunks',async()=>{
 const upstream=createServer(async(req,res)=>{
  const chunks=[];for await(const chunk of req)chunks.push(chunk);
  const body=JSON.parse(Buffer.concat(chunks));assert.equal(body.model,'deepseek-v4.1-flash');assert.equal(req.headers.authorization,'Bearer test');
  assert.deepEqual(body.tools,[{type:'function',name:'locate_tokens'}]);
  const text='data: '+JSON.stringify({type:'response.output_item.added',item:{type:'function_call',name:'locate_tokens',namespace:null,arguments:'{}',label:'测试'}})+'\n\n';
  res.writeHead(200,{'Content-Type':'text/event-stream'});const bytes=Buffer.from(text);const split=bytes.indexOf(Buffer.from('试'))+1;res.write(bytes.subarray(0,split));setImmediate(()=>res.end(Buffer.concat([bytes.subarray(split),Buffer.from('data: {"type":"response.completed"}\n\n')])));
 });
 await new Promise(resolve=>upstream.listen(0,'127.0.0.1',resolve));
 const router=await routerLink(`http://127.0.0.1:${upstream.address().port}`,'test');
 try {
  const r=await fetch(router.baseUrl+'/responses',{method:'POST',headers:{Authorization:'Bearer '+router.localKey},body:JSON.stringify({model:'deepseek-v4.1-flash',tools:[{type:'namespace',name:'mcp__trajectory',tools:[{type:'function',name:'locate_tokens'}]}]})});
  const event=JSON.parse((await r.text()).split('\n\n')[0].slice(5));assert.equal(event.item.namespace,'mcp__trajectory');assert.equal(event.item.label,'测试');
 }finally{router.close();upstream.close();}
});

test('disconnecting the local client cancels the upstream response',{timeout:5000},async()=>{
 let closed;
 const upstreamClosed=new Promise(resolve=>closed=resolve);
 const upstream=createServer(async(req,res)=>{
  for await(const _ of req){}
  res.on('close',closed);res.writeHead(200,{'Content-Type':'text/event-stream'});res.write('data: {"type":"response.created"}\n\n');
 });
 await new Promise(resolve=>upstream.listen(0,'127.0.0.1',resolve));
 const router=await routerLink(`http://127.0.0.1:${upstream.address().port}`,'private-provider-key');
 const controller=new AbortController();
 try{
  const response=await fetch(router.baseUrl+'/responses',{method:'POST',headers:{Authorization:'Bearer '+router.localKey},body:JSON.stringify({tools:[{type:'namespace',name:'mcp__trajectory',tools:[{type:'function',name:'locate_tokens'}]}]}),signal:controller.signal});
  await response.body.getReader().read();controller.abort();await upstreamClosed;
 }finally{router.close();upstream.closeAllConnections();upstream.close()}
});

test('multiline SSE data is one JSON value with preserved event fields',async()=>{
 const upstream=createServer(async(req,res)=>{
  for await(const _ of req){}
  res.writeHead(200,{'Content-Type':'text/event-stream'});
  res.end('event: response.output_item.added\ndata: {\ndata: "type":"response.output_item.added",\ndata: "item":{"type":"function_call","name":"locate_tokens"}\ndata: }\n\ndata: {"type":"response.completed"}\n\n');
 });
 await new Promise(resolve=>upstream.listen(0,'127.0.0.1',resolve));
 const router=await routerLink('http://127.0.0.1:'+upstream.address().port,'test');
 try{
  const response=await fetch(router.baseUrl+'/responses',{method:'POST',headers:{Authorization:'Bearer '+router.localKey},body:JSON.stringify({tools:[{type:'namespace',name:'mcp__trajectory',tools:[{name:'locate_tokens'}]}]})});
  const frame=(await response.text()).split('\n\n')[0];
  assert.match(frame,/^event: response.output_item.added\n/);
  assert.equal(JSON.parse(frame.split('\n')[1].slice(5)).item.namespace,'mcp__trajectory');
 }finally{router.close();upstream.close()}
});

test('untyped gateway errors become failed Responses events with their original reason',async()=>{
 const upstream=createServer(async(req,res)=>{
  for await(const _ of req){}
  res.writeHead(200,{'Content-Type':'text/event-stream'});
  res.end('data: '+JSON.stringify({error:{type:'api_error',message:'model service unavailable'}})+'\n\n');
 });
 await new Promise(resolve=>upstream.listen(0,'127.0.0.1',resolve));
 const router=await routerLink(`http://127.0.0.1:${upstream.address().port}`,'test');
 try{
  const response=await fetch(router.baseUrl+'/responses',{method:'POST',headers:{Authorization:'Bearer '+router.localKey},body:JSON.stringify({tools:[{type:'namespace',name:'mcp__trajectory',tools:[{type:'function',name:'locate_tokens'}]}]})});
  const event=JSON.parse((await response.text()).slice(5));
  assert.equal(event.type,'response.failed');assert.equal(event.response.status,'failed');
  assert.deepEqual(event.response.error,{code:'api_error',message:'model service unavailable'});
 }finally{router.close();upstream.close()}
});


test('a missing callable evidence reader fails before any provider request',async()=>{
 const router=await routerLink('http://127.0.0.1:1','test');
 try{
  const response=await fetch(router.baseUrl+'/responses',{method:'POST',headers:{Authorization:'Bearer '+router.localKey},body:'{}'});
  assert.equal(response.status,400);assert.equal((await response.json()).error.code,'auditor_tools_unavailable');
 }finally{router.close()}
});

test('a validated audit can compact context without tools and then resume tool use',async()=>{
 const received=[];
 const upstream=createServer(async(req,res)=>{
  let body='';for await(const chunk of req)body+=chunk;
  received.push(JSON.parse(body));res.writeHead(200,{'Content-Type':'application/json'});res.end('{}');
 });
 await new Promise(resolve=>upstream.listen(0,'127.0.0.1',resolve));
 const router=await routerLink(`http://127.0.0.1:${upstream.address().port}`,'test');
 const tools=[{type:'namespace',name:'mcp__trajectory',tools:[{type:'function',name:'locate_tokens'}]}];
 try{
  for(const body of [{tools},{tools:[],parallel_tool_calls:false,input:'Summarize context.'},{tools}]){
   const response=await fetch(router.baseUrl+'/responses',{method:'POST',headers:{Authorization:'Bearer '+router.localKey},body:JSON.stringify(body)});
   assert.equal(response.status,200);await response.json();
  }
  assert.deepEqual(received.map(r=>r.tools.length),[1,0,1]);
 }finally{router.close();upstream.close()}
});

test('connection failures retain the upstream cause as HTTP502 JSON',async()=>{
 const upstream=createServer();await new Promise(resolve=>upstream.listen(0,'127.0.0.1',resolve));
 const port=upstream.address().port;await new Promise(resolve=>upstream.close(resolve));
 const router=await routerLink('http://127.0.0.1:'+port,'private-provider-key');
 try{
  const response=await fetch(router.baseUrl+'/responses',{method:'POST',headers:{Authorization:'Bearer '+router.localKey},body:JSON.stringify({tools:[{type:'namespace',name:'mcp__trajectory',tools:[{name:'locate_tokens'}]}]})});
  assert.equal(response.status,502);
  const error=(await response.json()).error;
  assert.equal(error.code,'ECONNREFUSED');assert.match(error.message,/ECONNREFUSED/);assert.ok(!error.message.includes('private-provider-key'));
 }finally{router.close()}
});

test('broken SSE frames fail explicitly and do not contradict an already completed response',async()=>{
 for(const terminal of [false,true]){
  let connection;
  const upstream=createServer(async(req,res)=>{
   for await(const _ of req){}
   connection=res;
   res.writeHead(200,{'Content-Type':'text/event-stream'});
   res.write('data: '+JSON.stringify({type:terminal?'response.completed':'response.created'})+'\r\n\r\n');
  });
  await new Promise(resolve=>upstream.listen(0,'127.0.0.1',resolve));
  const router=await routerLink('http://127.0.0.1:'+upstream.address().port,'test');
  try{
   const response=await fetch(router.baseUrl+'/responses',{method:'POST',headers:{Authorization:'Bearer '+router.localKey},body:JSON.stringify({tools:[{type:'namespace',name:'mcp__trajectory',tools:[{name:'locate_tokens'}]}]})});
   const reader=response.body.getReader(),first=await reader.read();
   connection.write('event: response.output_text.delta\ndata: {"type":"response.output_text');
   connection.socket.destroy();
   const decoder=new TextDecoder();let text=decoder.decode(first.value);
   for(;;){const {done,value}=await reader.read();if(done)break;text+=decoder.decode(value,{stream:true})}
   const events=text.trim().split('\n\n').map(frame=>JSON.parse(frame.slice(5)));
   if(terminal)assert.deepEqual(events,[{type:'response.completed'}]);
   else{
    assert.deepEqual(events.map(e=>e.type),['response.created','response.failed']);
    assert.equal(events[1].response.status,'failed');assert.equal(events[1].response.error.code,'ECONNRESET');
    assert.match(events[1].response.error.message,/ECONNRESET/);assert.ok(!text.includes('response.output_text'));
   }
  }finally{router.close();upstream.closeAllConnections();upstream.close()}
 }
});

test('clean EOF without a terminal event remains a failed response',async()=>{
 const upstream=createServer(async(req,res)=>{for await(const _ of req){}res.writeHead(200,{'Content-Type':'text/event-stream'});res.end('data: {"type":"response.created"}\n\n')});
 await new Promise(resolve=>upstream.listen(0,'127.0.0.1',resolve));
 const router=await routerLink('http://127.0.0.1:'+upstream.address().port,'test');
 try{
  const response=await fetch(router.baseUrl+'/responses',{method:'POST',headers:{Authorization:'Bearer '+router.localKey},body:JSON.stringify({tools:[{type:'namespace',name:'mcp__trajectory',tools:[{name:'locate_tokens'}]}]})});
  const events=(await response.text()).trim().split('\n\n').map(frame=>JSON.parse(frame.slice(5)));
  assert.deepEqual(events.map(e=>e.type),['response.created','response.failed']);
  assert.equal(events[1].response.error.code,'upstream_incomplete_stream');
 }finally{router.close();upstream.close()}
});

test('terminal frames finish immediately even when the upstream stays open',{timeout:5000},async()=>{
 for(const frame of ['data: {"type":"response.completed"}\n\n','data: [DONE]\n\n']){
  const upstream=createServer(async(req,res)=>{for await(const _ of req){}res.writeHead(200,{'Content-Type':'text/event-stream'});res.write(frame)});
  await new Promise(resolve=>upstream.listen(0,'127.0.0.1',resolve));
  const router=await routerLink('http://127.0.0.1:'+upstream.address().port,'test');
  try{
   const response=await fetch(router.baseUrl+'/responses',{method:'POST',headers:{Authorization:'Bearer '+router.localKey},body:JSON.stringify({tools:[{type:'namespace',name:'mcp__trajectory',tools:[{name:'locate_tokens'}]}]})});
   const event=JSON.parse((await response.text()).trim().slice(5));
   if(frame.includes('[DONE]')){
    assert.equal(event.type,'response.failed');assert.equal(event.response.error.code,'upstream_incomplete_stream');
   }else assert.equal(event.type,'response.completed');
  }finally{router.close();upstream.closeAllConnections();upstream.close()}
 }
});
