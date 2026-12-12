export const FACETS={experiment:'Experiment',round:'Round',dataset:'Dataset',condition:'Condition',effort:'Reasoning effort',status:'Status',delivery:'Text delivery'};
const keys=Object.keys(FACETS);
const conditions={transcript_cot:'Transcript + CoT',with_introspect:'Single tool (superseded)',introspect_mcp:'+ Introspect MCP'};
export const conditionName=run=>conditions[run.condition]||run.condition||'Unrecorded';
export function facetValue(run,key){
 if(key==='effort')return run.reasoning_effort||'Unrecorded';
 if(key==='delivery')return ['sdk_intact_reader_delivery','sdk_initial_transcript'].includes(run.measured_coverage?.source)?(run.measured_coverage.complete?'complete':'incomplete'):'unverified';
 return String(run[key]??'')||'Unrecorded';
}
export function facetLabel(key,value){
 if(key==='condition')return conditionName({condition:value});
 if(key==='delivery')return {complete:'Complete · verified',incomplete:'Incomplete',unverified:'Not verified'}[value]||value;
 if(key==='effort'&&value==='provider_default')return 'Provider default';
 return value;
}
// OR within a facet, AND across facets. Counts exclude their own facet.
export function filterRuns(runs,selections={},query=''){
 const terms=query.toLowerCase().split(/\s+/).filter(Boolean),visible=[];
 const counts=Object.fromEntries(keys.map(key=>[key,new Map()]));
 for(const run of runs){
  const values=Object.fromEntries(keys.map(key=>[key,facetValue(run,key)]));
  if(terms.length){
   const text=[run.title,run.trace,run.id,run.model,conditionName(run),...Object.values(values)].join(' ').toLowerCase();
   if(!terms.every(term=>text.includes(term)))continue;
  }
  const misses=keys.filter(key=>selections[key]?.size&&!selections[key].has(values[key]));
  if(!misses.length)visible.push(run);
  if(misses.length>1)continue;
  for(const key of keys)if(!misses.length||misses[0]===key)counts[key].set(values[key],(counts[key].get(values[key])||0)+1);
 }
 return {runs:visible,counts};
}
