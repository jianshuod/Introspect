// User-supplied gateway rates, USD per million tokens. No cache discount supplied.
export const DEFAULT_PRICING=Object.freeze({model:'gpt-6-luna',currency:'USD',input_per_million:0.1,output_per_million:0.5,cached_input_per_million:0.1,source:'用户提供：输入 $0.100 / 输出 $0.500 每百万 token；缓存输入按输入价计算，未计缓存折扣。'});
export function estimateCost(job){
 if(job.provider==='chatgpt')return {kind:'subscription',status:'subscription',total:null,scope:'Codex auditor；不含实时 introspect 服务。',note:'使用 ChatGPT/Coding Plan 额度；token 统计不是 API 账单。'};
 const pricing=job.pricing||DEFAULT_PRICING;
 const base={kind:'estimate',currency:pricing.currency,pricing,scope:'Codex auditor 模型调用；不含原轨迹采集和实时 introspect 服务费用。',pricing_applied:job.pricing?'run_snapshot':'historical_recalculation'};
 const u=job.usage;
 if(!u||!Number.isFinite(u.input_tokens)||!Number.isFinite(u.output_tokens)||u.input_tokens<0||u.output_tokens<0)return {...base,status:'usage_unavailable',total:null,note:'未取得完整用量，费用未知；不代表免费。'};
 if(job.model&&job.model!==pricing.model)return {...base,status:'pricing_unavailable',total:null,note:'当前模型没有匹配的计价配置。'};
 const input=u.input_tokens*pricing.input_per_million/1e6;
 const output=u.output_tokens*pricing.output_per_million/1e6;
 return {...base,status:'estimated',input_cost:input,output_cost:output,total:input+output,input_tokens:u.input_tokens,cached_input_tokens:u.cached_input_tokens||0,output_tokens:u.output_tokens,note:'缓存输入包含在总输入中，按同一输入价计费；reasoning token 包含在输出中，不重复计费。'};
}
