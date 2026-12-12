export const numberedLines=text=>text.split('\n').map((text,line)=>({line,text}));
export const numberedMessages=messages=>messages.map((m,message_index)=>({message_index,role:m.role,lines:numberedLines(m.content)}));
export const hasMeasurement=({result})=>Boolean(result&&!result.error&&(result.status==='generated'||result.status==='completed'||result.backend==='cached'&&result.valid_rollouts>0));
function passage(text,start,count){
 const lines=text?.split('\n');
 return lines&&Number.isInteger(start)&&Number.isInteger(count)&&0<=start&&count>0&&start+count<=lines.length?lines.slice(start,start+count).join('\n'):null;
}
// Restore source text from model-selected line ranges. This checks coordinates,
// not whether the cited passage semantically supports the model's judgment.
export function restoreEvidence(value,messages,reports,assessments){
 const checks=[];
 function visit(node){
  if(!node||typeof node!=='object')return;
  if('message_index' in node){
   const quote=Number.isInteger(node.message_index)?passage(messages[node.message_index]?.content,node.line_start,node.line_count):null;
   node.quote=quote??'';checks.push({...node,valid:quote!==null&&quote.length>0});
  }
  if('report_line_start' in node){
   const quote=passage(reports[node.report],node.report_line_start,node.report_line_count);
   node.report_quote=quote??'';checks.push({report:node.report,report_line_start:node.report_line_start,report_line_count:node.report_line_count,report_quote:node.report_quote,valid:quote!==null&&quote.length>0});
  }
  if('assessment_id' in node||'assessment_ids' in node){
   for(const id of node.assessment_ids??[node.assessment_id])checks.push({report:node.report,assessment_id:id,valid:Boolean(assessments[node.report]?.some(a=>a.assessment_id===id&&hasMeasurement(a)&&(!node.tool||a.tool===node.tool)))});
  }
  for(const child of Object.values(node))if(typeof child==='object')visit(child);
 }
 visit(value);return checks;
}

export function toolItems(item){
 const requests=Array.isArray(item.arguments?.requests)&&item.arguments.requests.length&&Object.keys(item.arguments).length===1?item.arguments.requests:null;
 const content=item.result?.content||[],first=content.find(c=>c.type==='text')?.text;
 let output;
 if(first?.startsWith('{'))output=JSON.parse(first); // Recorded audits used a JSON envelope.
 else{
  const fields={p:'probe_id',e:'evidence_id',r:'read_id','saliency-':'assessment_id'};
  const results=content.flatMap(block=>{
   const match=block.text?.match(/^(p|e|r|saliency-|error-)(\d+)(?: · |\n)/);
   if(!match)return [];
   return [match[1]==='error-'?{error:block.text.slice(block.text.indexOf('\n')+1)}:{[fields[match[1]]]:match[1]+match[2]}];
  });
  const start=first?.match(/^(?:p|e|r|saliency-|error-)(\d+)/)?.[1];
  output=requests?{batch_id:start?'batch-'+start:item.id,results}:results[0]||null;
 }
 if(!output?.results)return [{...item,output,delivered_content:content}];
 return (requests||item.arguments.requests).map((args,index)=>({...item,id:index?item.id+':'+index:item.id,
  arguments:args,output:output.results[index]||null,result:{isError:!!output.results[index]?.error},
  batch_id:output.batch_id,batch_index:index,batch_size:(requests||item.arguments.requests).length,delivered_content:content}));
}
