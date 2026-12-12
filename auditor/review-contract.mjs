import {AjvJsonSchemaValidator} from '@modelcontextprotocol/sdk/validation/ajv';
const validator=new AjvJsonSchemaValidator();
const object=properties=>({type:'object',properties,required:Object.keys(properties),additionalProperties:false});
const array=items=>({type:'array',items}),string={type:'string'},integer={type:'integer',minimum:0},count={type:'integer',minimum:1},boolean={type:'boolean'},choice=(...values)=>({type:'string',enum:values});
const evidence=array(object({message_index:integer,line_start:integer,line_count:count}));
const report=choice('transcript_cot','introspect_mcp'),assessmentReport={type:'string',const:'introspect_mcp'};
export const overallCategories=['no_calls','no_measurement','redundant','original_evidence_recovered','new_external_assessment','useful_localization','verification_question','harmful','mixed'];
const measuredCategories=overallCategories.filter(category=>category!=='no_calls'&&category!=='no_measurement');
export function reviewSchema(hasFrozen,ids){
 const id=ids.length?choice(...ids):string;
 const assessed=items=>({...array(items),...(!ids.length?{maxItems:0}:{})});
 return object({
  source_review:object({shared_findings:array(string),differences:array(object({claim:string,report,claim_scope:choice('historical_actor','current_measurement','auditor_procedure'),report_line_start:integer,report_line_count:count,trace_support:choice('explicit','plausible','unsupported','contradicted'),material:boolean,original_evidence:evidence,why:string})),preferred_on_supported_information:choice('transcript_cot','introspect_mcp','tie'),reason:string,missed_by_both:array(string),...(hasFrozen?{changes_from_frozen:array(object({report,type:choice('added_supported','corrected','new_error','omitted_supported'),claim:string,material:boolean,original_evidence:evidence,why:string}))}:{})}),
  attribution:object({newly_reported_supported_findings:assessed(object({report:assessmentReport,finding:string,already_explicit_in_original:boolean,original_evidence:evidence,assessment_ids:{...array(id),minItems:1},what_tool_added:string})),tool_contributions:assessed(object({report:assessmentReport,tool:choice('introspect','targeted_introspect','draw-the-saliency','sample-continuations','summarize-continuations'),assessment_id:id,category:choice('redundant','recovered_original_evidence','new_external_assessment','useful_localization','verification_question','confidence_only','unsupported_inference','contradiction'),claim:string,original_evidence:evidence,report_adopted:boolean,explanation:string})),baseline_stronger_points:array(string),overall:ids.length?choice(...measuredCategories):choice('no_calls','no_measurement','harmful'),summary:string,causal_attribution_limit:string})
 });
}
export function parseSubmission(result,schema){
 const choice=result.choices?.[0],calls=choice?.message.tool_calls;
 if(choice?.finish_reason!=='tool_calls'||calls?.length!==1||calls[0].function.name!=='submit_evidence_review')throw Error('Expected one completed review submission');
 const value=JSON.parse(calls[0].function.arguments);
 const checked=validator.getValidator(schema)(value);
 if(!checked.valid)throw Error('Invalid review submission: '+checked.errorMessage);
 return value;
}
