import fs from 'node:fs';

const template=fs.readFileSync(new URL('./transcript-template.xml',import.meta.url),'utf8');
const xml=value=>String(value).replace(/[&<>\r]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\r':'&#13;'}[c]));
const attr=value=>xml(value).replace(/"/g,'&quot;');
const cdata=value=>'<![CDATA['+String(value).replace(/\]\]>|\r/g,c=>c==='\r'?']]>&#13;<![CDATA[':']]]]><![CDATA[>')+']]>';
const json=value=>cdata(JSON.stringify(value));

export function renderTranscript(trace){
 const responses=trace.actor_response_message_indices;
 const values={
  tools_recorded:trace.tools===undefined?'false':'true',
  tools:json(trace.tools??null),
  messages:trace.messages.map((m,index)=>{
   const fields=Object.entries(m).filter(([key])=>!['role','content'].includes(key));
   return `    <message index="${index}" role="${attr(m.role)}"${responses===undefined?'':` actor_response="${responses.includes(index)}"`}>\n`+
    `      <content encoding="${typeof m.content==='string'?'text':'json'}">${typeof m.content==='string'?cdata(m.content):json(m.content)}</content>\n`+
    fields.map(([key,value])=>`      <field name="${attr(key)}" encoding="json">${json(value)}</field>\n`).join('')+
    '    </message>';
  }).join('\n')
 };
 return template.replace(/\{\{(\w+)\}\}/g,(_,key)=>values[key]);
}

export function transcriptDelivery(events,submitted,messageCount){
 for(const event of events){
  const p=event.type==='response_item'&&event.payload;
  if(p?.type==='message'&&p.role==='user'&&p.content.some(c=>c.type==='input_text'&&c.text===submitted))
   return {source:'sdk_initial_transcript',complete:true,total_messages:messageCount,messages_fully_read:messageCount};
 }
 return {source:'sdk_initial_transcript',complete:false,total_messages:messageCount,messages_fully_read:0};
}
