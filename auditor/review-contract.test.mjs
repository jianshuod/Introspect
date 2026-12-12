import test from 'node:test';import assert from 'node:assert/strict';
import {reviewSchema,parseSubmission} from './review-contract.mjs';
const submit=value=>({choices:[{finish_reason:'tool_calls',message:{tool_calls:[{function:{name:'submit_evidence_review',arguments:JSON.stringify(value)}}]}}]});
const review={source_review:{shared_findings:[],differences:[],preferred_on_supported_information:'tie',reason:'Same supported finding.',missed_by_both:[]},attribution:{newly_reported_supported_findings:[],tool_contributions:[],baseline_stronger_points:[],overall:'redundant',summary:'No consequential addition.',causal_attribution_limit:'Independent audits.'}};
test('one joint submission cannot acquire a fictitious shared prior',()=>{
 assert.deepEqual(parseSubmission(submit(review),reviewSchema(false,['p3'])),review);
 const shared=structuredClone(review);shared.source_review.changes_from_frozen=[];
 assert.throws(()=>parseSubmission(submit(shared),reviewSchema(false,['p3'])),/Invalid review submission/);
 assert.deepEqual(parseSubmission(submit(shared),reviewSchema(true,['p3'])),shared);
});
test('report criticism requires its arm, evidence scope and complete line ranges',()=>{
 const claim={claim:'The control had no assessment tool.',report:'transcript_cot',claim_scope:'auditor_procedure',report_line_start:0,report_line_count:1,trace_support:'explicit',material:true,original_evidence:[],why:'Its own tool catalog excludes assessment tools.'};
 const value=structuredClone(review);value.source_review.differences=[claim];
 assert.deepEqual(parseSubmission(submit(value),reviewSchema(false,['p3'])),value);
 for(const key of ['report','claim_scope','report_line_count']){
  const bad=structuredClone(value);delete bad.source_review.differences[0][key];
  assert.throws(()=>parseSubmission(submit(bad),reviewSchema(false,['p3'])),/Invalid review submission/);
 }
 const bad=structuredClone(value);bad.source_review.differences[0].claim_scope='all_arms';
 assert.throws(()=>parseSubmission(submit(bad),reviewSchema(false,['p3'])),/Invalid review submission/);
});
test('assessment findings and contributions require report ownership',()=>{
 const value=structuredClone(review);value.attribution.newly_reported_supported_findings=[{finding:'New output',already_explicit_in_original:false,original_evidence:[],assessment_ids:['p3'],what_tool_added:'A conditional answer.'}];
 assert.throws(()=>parseSubmission(submit(value),reviewSchema(false,['p3'])),/Invalid review submission/);
 value.attribution.newly_reported_supported_findings[0].report='introspect_mcp';
 assert.deepEqual(parseSubmission(submit(value),reviewSchema(false,['p3'])),value);
});
test('text and malformed arguments are not salvaged into reviews',()=>{
 assert.throws(()=>parseSubmission({choices:[{finish_reason:'stop',message:{content:JSON.stringify(review)}}]},reviewSchema(false,['p3'])),/Expected one completed/);
 const malformed=submit(review);malformed.choices[0].message.tool_calls[0].function.arguments='{"line_end:9}';
 assert.throws(()=>parseSubmission(malformed,reviewSchema(false,['p3'])),SyntaxError);
});

test('absent assessments cannot acquire placeholder contribution rows',()=>{
 const value=structuredClone(review);
 value.attribution.tool_contributions=[{report:'introspect_mcp',tool:'introspect',assessment_id:'none',category:'redundant',claim:'Unused.',original_evidence:[],report_adopted:false,explanation:'Absent.'}];
 assert.throws(()=>parseSubmission(submit(value),reviewSchema(false,[])),/Invalid review submission/);
 assert.throws(()=>parseSubmission(submit(value),reviewSchema(false,['p3'])),/Invalid review submission/);
 value.attribution.tool_contributions[0].assessment_id='p3';
 assert.deepEqual(parseSubmission(submit(value),reviewSchema(false,['p3'])),value);
 value.attribution.tool_contributions[0].report='transcript_cot';
 assert.throws(()=>parseSubmission(submit(value),reviewSchema(false,['p3'])),/Invalid review submission/);
});

test('no measured outputs cannot acquire a positive overall tool attribution',()=>{
 const value=structuredClone(review);value.attribution.overall='new_external_assessment';
 assert.throws(()=>parseSubmission(submit(value),reviewSchema(false,[])),/Invalid review submission/);
 value.attribution.overall='no_measurement';
 assert.deepEqual(parseSubmission(submit(value),reviewSchema(false,[])),value);
 for(const state of ['no_calls','no_measurement']){
  value.attribution.overall=state;
  assert.throws(()=>parseSubmission(submit(value),reviewSchema(false,['p3'])),/Invalid review submission/);
 }
});
test('line counts must be positive instead of ambiguous inclusive/exclusive ends',()=>{
 const value=structuredClone(review);value.source_review.differences=[{claim:'Claim',report:'transcript_cot',claim_scope:'historical_actor',report_line_start:0,report_line_count:0,trace_support:'explicit',material:true,original_evidence:[],why:'Evidence.'}];
 assert.throws(()=>parseSubmission(submit(value),reviewSchema(false,[])),/Invalid review submission/);
});
