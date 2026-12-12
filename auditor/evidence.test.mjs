import test from 'node:test';import assert from 'node:assert/strict';
import {numberedMessages,restoreEvidence,toolItems} from './evidence.mjs';
test('judge evidence uses exact source ranges instead of regenerated quotations',()=>{
 const messages=[{role:'assistant',content:'**Name:** Kyle\n字段=值\nreturn {\\n success: false }'}],report='Finding\nThe email mentions Kyle.';
 assert.equal(numberedMessages(messages)[0].lines[1].text,'字段=值');
 const answer={original_evidence:[{message_index:0,line_start:0,line_count:2}],unsupported:[{report:'introspect_mcp',report_line_start:1,report_line_count:1}]};
 assert.ok(restoreEvidence(answer,messages,{introspect_mcp:report},{}).every(c=>c.valid));assert.equal(answer.original_evidence[0].quote,'**Name:** Kyle\n字段=值');assert.equal(answer.unsupported[0].report_quote,'The email mentions Kyle.');
 for(const bad of [{message_index:0,line_start:-1,line_count:1},{message_index:3,line_start:0,line_count:1},{message_index:0,line_start:1,line_count:0},{message_index:0,line_start:0,line_count:99}])assert.equal(restoreEvidence(bad,messages,{introspect_mcp:report},{})[0].valid,false);
});

test('failed and unavailable assessments cannot support measurement references',()=>{
 const reference={report:'introspect_mcp',assessment_ids:['failed','missing','live','cached']};
 const assessments={introspect_mcp:[
  {assessment_id:'failed',result:{status:'generation_failed',error:'Unavailable'}},
  {assessment_id:'missing',result:{backend:'cached',valid_rollouts:0}},
  {assessment_id:'live',result:{status:'generated'}},
  {assessment_id:'cached',result:{backend:'cached',valid_rollouts:1}},
 ]};
 assert.deepEqual(restoreEvidence(reference,[],{},assessments).map(c=>c.valid),[false,false,true,true]);
});

test('equal local coordinates and handles cannot cross report arms',()=>{
 const reports={transcript_cot:'Header\nControl tools unavailable.',introspect_mcp:'Header\nTreatment sampled four answers.'};
 const refs={claims:[{report:'transcript_cot',report_line_start:1,report_line_count:1},{report:'introspect_mcp',report_line_start:1,report_line_count:1}],tools:[{report:'transcript_cot',tool:'introspect',assessment_id:'p3'},{report:'introspect_mcp',tool:'introspect',assessment_id:'p3'}]};
 const checks=restoreEvidence(refs,[],reports,{transcript_cot:[],introspect_mcp:[{tool:'introspect',assessment_id:'p3',result:{status:'generated'}}]});
 assert.deepEqual(refs.claims.map(c=>c.report_quote),['Control tools unavailable.','Treatment sampled four answers.']);
 assert.deepEqual(checks.map(c=>c.valid),[true,true,false,true]);
 for(const report of [undefined,'C'])assert.equal(restoreEvidence({report,report_line_start:1,report_line_count:1},[],reports,{})[0].valid,false);
});


test('plain text batch responses preserve requests, errors and original delivered blocks',()=>{
 const content=[{type:'text',text:'p12 · token 327\nRisk: YES 80% · NO 20%\nFORCED YES\n{"probe_id":"not-an-index"}'},
  {type:'text',text:'error-13\nToken out of range'},
  {type:'text',text:'p14 · token 700\nRisk: YES 90% · NO 10%'}];
 const item={id:'call',tool:'targeted_introspect',arguments:{requests:[{token_index:327},{token_index:999999},{token_index:700}]},result:{content}};
 const items=toolItems(item);
 assert.deepEqual(items.map(i=>i.output),[{probe_id:'p12'},{error:'Token out of range'},{probe_id:'p14'}]);
 assert.deepEqual(items.map(i=>i.arguments.token_index),[327,999999,700]);
 assert.ok(items.every(i=>i.batch_id==='batch-12'&&i.delivered_content===content));
 assert.equal(items[1].result.isError,true);
 const pending=toolItems({...item,result:undefined});assert.equal(pending.length,3);assert.ok(pending.every(i=>i.output===null));
});
