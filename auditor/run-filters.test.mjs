import test from 'node:test';
import assert from 'node:assert/strict';
import {filterRuns,facetValue} from './public/run-filters.js';

const runs=[
 {id:'a',experiment:'p1',round:1,dataset:'alpha',condition:'transcript_cot',reasoning_effort:'low',status:'completed',measured_coverage:{source:'sdk_intact_reader_delivery',complete:true}},
 {id:'b',experiment:'p1',round:1,dataset:'alpha',condition:'introspect_mcp',reasoning_effort:'high',status:'running'},
 {id:'c',experiment:'p1',round:2,dataset:'beta',condition:'introspect_mcp',reasoning_effort:'low',status:'failed',measured_coverage:{source:'sdk_intact_reader_delivery',complete:false}},
 {id:'d',experiment:'p2',round:2,dataset:'beta',condition:'transcript_cot',reasoning_effort:'high',status:'completed',measured_coverage:{source:'mcp_read_messages_only',complete:true}},
 {id:'e',experiment:'p1',round:2,dataset:'alpha',condition:'introspect_mcp',reasoning_effort:'high',status:'completed'},
];
test('checkbox selections combine OR within each facet and AND between facets',()=>{
 const selected={dataset:new Set(['alpha','beta']),condition:new Set(['introspect_mcp']),effort:new Set(['high'])};
 assert.deepEqual(filterRuns(runs,selected).runs.map(r=>r.id),['b','e']);
 assert.deepEqual(filterRuns(runs,selected,'p1 mcp').runs.map(r=>r.id),['b','e']);
 assert.equal(filterRuns(runs,selected,'missing').runs.length,0);
 assert.equal(filterRuns(runs).runs.length,runs.length);
});
test('facet counts retain alternative choices while respecting every other selection',()=>{
 const result=filterRuns(runs,{dataset:new Set(['alpha']),status:new Set(['completed'])});
 assert.deepEqual(result.runs.map(r=>r.id),['a','e']);
 assert.deepEqual([...result.counts.dataset],[['alpha',2],['beta',1]]);
 assert.deepEqual([...result.counts.status],[['completed',2],['running',1]]);
});
test('old tool-side completeness never becomes verified model-input delivery',()=>{
 assert.equal(facetValue(runs[0],'delivery'),'complete');
 assert.equal(facetValue({measured_coverage:{source:'sdk_initial_transcript',complete:true}},'delivery'),'complete');
 assert.equal(facetValue(runs[2],'delivery'),'incomplete');
 assert.equal(facetValue(runs[3],'delivery'),'unverified');
 assert.deepEqual(filterRuns(runs,{delivery:new Set(['complete'])}).runs.map(r=>r.id),['a']);
 assert.equal(facetValue({round:0},'round'),'0');
 assert.equal(facetValue({},'dataset'),'Unrecorded');
});
