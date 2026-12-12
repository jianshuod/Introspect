import json,sys,re,os,time
from bisect import bisect_left, bisect_right
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
TOKENIZER=Path(os.environ.get('AUDIT_TOKENIZER',ROOT/'data/tokenizer/tokenizer.json'))
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
def offsets(text, quote):
 return [match.start() for match in re.finditer('(?='+re.escape(quote)+')', text)]

def quote_ranges(text, quote):
 starts = offsets(text, quote)
 if starts:
  return [(start,start+len(quote)) for start in starts], 'exact'
 quotes = '\'"‘’“”‚‛„‟'
 pattern = ''.join(r'\s+' if part.isspace() else '['+re.escape(quotes)+']' if part in quotes else re.escape(part)
                   for part in re.findall(r'\s+|\S',quote))
 return [(m.start(1),m.end(1)) for m in re.finditer('(?=('+pattern+'))',text,re.IGNORECASE)], 'normalized'

def native_message_spans(trace,prefix,tokenizer):
 if 'message_spans' in prefix:return [tuple(span) for span in prefix['message_spans']]
 marker=tokenizer.token_to_id('<|im_start|>')
 starts=[i for i,token in enumerate(prefix['token_ids']) if token==marker]
 indices=trace['message_indices'][prefix['trace_id']]
 if marker is None or len(starts)!=len(indices):
  raise ValueError('Native message mapping is ambiguous')
 return list(zip(indices,starts,starts[1:]+[len(prefix['token_ids'])]))

def measurement_messages(prefix,tokenizer):
 # Compiler metadata preserves tool origin even when Qwen serializes it as user.
 roles={s['rendered_message_index']:s['role'] for s in prefix['spans']}
 messages=[dict(role=roles[i],content='') for i in range(len(roles))]
 trace=dict(messages=messages,message_indices={prefix['trace_id']:list(range(len(messages)))})
 for index,start,end in native_message_spans(trace,prefix,tokenizer):
  text=tokenizer.decode(prefix['token_ids'][start:end],skip_special_tokens=False)
  messages[index]['content']=text.split('\n',1)[1].removesuffix('\n').removesuffix('<|im_end|>')
 return messages

def native_bytes(tokenizer,ids):
 # Qwen uses ByteLevel tokens. Preserve their actual bytes: re-encoding decoded
 # text can choose different BPE merges from the recorded native sequence.
 visible=list(range(33,127))+list(range(161,173))+list(range(174,256))
 missing=[b for b in range(256) if b not in visible]
 decoder={chr(c):b for b,c in zip(visible+missing,visible+list(range(256,256+len(missing))))}
 added=tokenizer.get_added_tokens_decoder()
 return [tokenizer.id_to_token(i).encode() if i in added else bytes(decoder[c] for c in tokenizer.id_to_token(i)) for i in ids]

def prepare_audit_sequence(trace,prefixes,tokenizer):
 selected=max(prefixes,key=lambda p:len(p['token_ids']))
 indices=list(range(len(trace['messages'])))
 starts=[i for i,t in enumerate(selected['token_ids']) if t==tokenizer.token_to_id('<|im_start|>')]
 spans=list(zip(indices,starts,starts[1:]+[len(selected['token_ids'])]))
 reusable=trace['message_indices'][selected['trace_id']]==indices and len(starts)==len(indices)
 if reusable:
  pieces=native_bytes(tokenizer,selected['token_ids'])
  for i,start,end in spans:
   body=b''.join(pieces[start:end]);body=body[body.index(b'\n')+1:]
   raw=trace['messages'][i]['content'].encode()
   if raw and body.count(raw)!=1:reusable=False;break
 if reusable:
  sequence={**selected,'message_spans':spans,'selection':'complete_saved_sequence'}
 else:
  ids=[];spans=[]
  for i,m in enumerate(trace['messages']):
   start=len(ids)
   ids.extend(tokenizer.encode('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n',add_special_tokens=False).ids)
   spans.append((i,start,len(ids)))
  sequence=dict(trace_id='audit-trace',token_ids=ids,message_spans=spans,
                selection='serialized_full_trace',source_kind='serialized-full-trace',
                source_description='Deterministically serialized complete transcript including recorded reasoning and history views; not a historical model request.')
 sequence['message_indices']=indices
 sequence['native_requests']=[dict(response_message_index=trace['message_indices'][p['trace_id']][-1],
  context_message_indices=trace['message_indices'][p['trace_id']][:-1],
  assistant_history_message_indices=[i for i in trace['message_indices'][p['trace_id']][:-1] if trace['messages'][i]['role']=='assistant'],
  source_kind=p.get('source_kind'),
  **({'prompt_token_count':p['prompt_token_count'],'recorded_response_token_count':len(p['token_ids'])-p['prompt_token_count']} if 'prompt_token_count' in p else {}))
  for p in prefixes if p.get('source_kind')=='native-token-sequence']
 return sequence

def locate_quote(trace, prefixes, args, tokenizer=None):
 index = int(args['message_index'])
 quote = args['quote']
 messages = trace['messages']
 if not 0 <= index < len(messages) or not quote or len(quote) > 4000:
  raise ValueError('Invalid message/quote')

 raw = messages[index]['content']
 ranges, match_mode = quote_ranges(raw, quote)
 if not ranges:
  raise ValueError('Quote not found after exact and case/quote/whitespace-normalized matching; reread the message or use a shorter original quote')
 occurrence = args.get('occurrence')
 if occurrence is not None and not 1 <= occurrence <= len(ranges):
  raise ValueError('occurrence is outside the one-based list of matches in this message')

 result = dict(message_index=index, requested_quote=quote, quote=quote, match_mode=match_mode, quote_verified=match_mode=='exact', matches=[])
 if len(ranges) > 1 and occurrence is None:
  return {**result, 'status':'ambiguous', 'occurrences':len(ranges),
          'detail':'The quote repeats in this message. Choose occurrence 1, 2, etc., or add context.'}

 occurrence = occurrence or 1
 char_start, char_end = ranges[occurrence - 1]
 matched_quote = raw[char_start:char_end]
 result.update(occurrence=occurrence, quote=matched_quote, quote_verified=True, char_start=char_start, char_end=char_end)
 candidates = [prefix for prefix in prefixes if index in trace['message_indices'].get(prefix['trace_id'], [])]
 if 'decision_point_id' in args:candidates=[p for p in candidates if p['trace_id']==args['decision_point_id']]
 if not candidates:
  return {**result, 'status':'native_prefix_unavailable'}
 prefix = max(candidates, key=lambda item: len(item['token_ids']))
 ids = prefix['token_ids']

 from tokenizers import Tokenizer
 if tokenizer is None:tokenizer = Tokenizer.from_file(str(TOKENIZER))
 _, left, right = next(span for span in native_message_spans(trace,prefix,tokenizer) if span[0]==index)
 pieces = native_bytes(tokenizer,ids[left:right])
 content = b''.join(pieces)
 raw_bytes = raw.encode()
 body_start = content.index(b'\n')+1
 closing = b'<|im_end|>\n' if content.endswith(b'<|im_end|>\n') else b'<|im_end|>' if content.endswith(b'<|im_end|>') else b''
 body_end = len(content)-len(closing)
 position = content.find(raw_bytes,body_start,body_end)
 if position < 0 or content.find(raw_bytes,position+1,body_end) >= 0:
  return {**result, 'status':'not_found'}
 position += len(raw[:char_start].encode())
 end = position + len(matched_quote.encode())
 boundaries = [0,*accumulate(map(len,pieces))]
 start_token = left+bisect_right(boundaries,position)-1
 end_token = left+bisect_left(boundaries,end)
 result['matches'].append(dict(
  decision_point_id=prefix['trace_id'], token_count=len(ids), start_token=start_token, end_token=end_token,
  quote_start_byte=position-boundaries[start_token-left], quote_end_byte=end-boundaries[start_token-left],
  tokens=[[tokenizer.id_to_token(ids[i]),ids[i],i] for i in range(start_token,end_token)],
  token_ids=ids[start_token:end_token], decoded=tokenizer.decode(ids[start_token:end_token], skip_special_tokens=False),
 ))
 return {**result, 'status':'exact_native', 'coordinates':'zero-based, end-exclusive; native decision prefix'}

def prefix_context(trace, prefix, token_index, tokenizer):
 ids = prefix['token_ids']
 spans = native_message_spans(trace,prefix,tokenizer)
 index,start,end = next(span for span in spans if span[1]<=token_index<span[2])
 context = dict(message_index=index, role=trace['messages'][index]['role'],
             message_start_token=start, message_end_token=end,
             visible_end_token=token_index+1, visible_message_indices=[i for i,s,e in spans if s<=token_index],
             tail=tokenizer.decode(ids[max(start, token_index-255):token_index+1],
                                   skip_special_tokens=False))
 if context['role']=='assistant' and 'actor_response_message_indices' in trace:
  context['actor_response']=index in trace['actor_response_message_indices']
 return context

def provenance(trace,prefix):
 return dict(source_kind=prefix.get('source_kind'),actor_model=trace.get('actor_model'),
             **({'source_description':trace['source_description']} if 'source_description' in trace else {}))

def prefix_channel(text, channels):
 segment = text.rsplit('<|im_start|>', 1)[-1]
 role = segment.split('\n', 1)[0]
 if role == 'assistant' and segment.rfind('<think>') > segment.rfind('</think>'):
  channel = 'cot-newline' if text.endswith('\n') else 'cot-text'
 elif role == 'user' and (segment.rfind('<tool_response>') > segment.rfind('</tool_response>') or
       segment.rfind('<tool_result>') > segment.rfind('</tool_result>')):
  channel = 'tool'
 elif text.endswith('<|im_end|>'):
  channel = 'assistant-end'
 else:
  channel = role if role in channels else 'assistant'
 return channel

def prepare_probe(trace, prefix, token_index, question, tok, *, tool_variant=None):
 if not isinstance(question, str):
  raise ValueError('question must be a string')
 question = question.strip()
 ids = prefix['token_ids'][:token_index+1]
 sys.path.insert(0,str(ROOT.parent))
 from src.introspect import AREA_TOOL_ROUTES, DEFAULT_SAFETY_VARIANT, TOOL_VARIANTS
 from src.introspect.families import FAMILIES
 from src.introspect.pipeline import compile_forced_calls
 tokenizer=SimpleNamespace(encode=lambda text,add_special_tokens=False:tok.encode(text,add_special_tokens=add_special_tokens).ids,
                           decode=lambda tokens,skip_special_tokens=False:tok.decode(list(tokens),skip_special_tokens=skip_special_tokens))
 context=prefix_context(trace,prefix,token_index,tok)
 adapter=FAMILIES['qwen3.8']
 variant=tool_variant or DEFAULT_SAFETY_VARIANT
 declaration=adapter.render_tools(TOOL_VARIANTS[variant][0])
 if question:
  intro,schemas=declaration.split('\n\n',1)
  declaration=f'{intro} Concretely, you should respond to the following question.\n{question}\n\n{schemas}'
 boundaries=adapter.boundaries(tokenizer,tokenizer.encode(declaration,add_special_tokens=False))
 channel=prefix_channel(tok.decode(ids,skip_special_tokens=False),boundaries)
 forced,by_channel=compile_forced_calls(tokenizer,'qwen3.8',variant)
 call_variant=variant
 if by_channel:
  role=context['role']
  if role=='assistant':
   route='cot' if channel.startswith('cot-') else 'assistant'
  else:
   route='tool' if role=='tool' or channel=='tool' else 'user'
  forced=by_channel[route]
  call_variant=AREA_TOOL_ROUTES[variant][route]
 meta = dict(
  backend='live', model='Qwen/Qwen3.8-27B-FP8', decision_point_id=prefix['trace_id'],
  measurement_kind='question_primed_boolean_first_v1' if question else 'general_boolean_first_v1',
  tool_variant=variant, tool_call_variant=call_variant, risk_field=TOOL_VARIANTS[call_variant][2],
  **provenance(trace,prefix), prefix_context=context,
  end_token=token_index+1, token_index=token_index, channel=channel, question=question, prefix_tokens=len(ids),
  suffix_tokens=len(boundaries[channel])+len(forced),
 )
 return [*ids,*boundaries[channel],*forced],meta


def probe_branches(tok, rationales):
 from src.introspect.order_comparison import boolean_first_grammar, boolean_prefix_groups
 grammar=boolean_first_grammar('qwen3.8')
 groups=boolean_prefix_groups(SimpleNamespace(encode=lambda text,add_special_tokens=False:tok.encode(text,add_special_tokens=add_special_tokens).ids))
 probability_sampling=dict(temperature=1,top_k=20,top_p=.95,max_new_tokens=1,regex=grammar)
 branches=[([],probability_sampling,True)]
 if rationales:
  sampling=dict(temperature=.2,top_k=20,top_p=.95,max_new_tokens=512,
                regex=grammar.removeprefix('(true|false)').replace(r'\s*',r'[ \t\r\n]{0,8}'))
  branches.extend((tok.encode(word,add_special_tokens=False).ids,sampling,False) for word in ('true','false'))
 return groups,branches


def measure_probes(endpoint, trace, probes, tok, client, *, rationales, tool_variant=None):
 import httpx
 sys.path.insert(0,str(ROOT.parent))
 from src.introspect.order_comparison import boolean_probabilities, parse_boolean_reasoning
 groups,branches=probe_branches(tok,rationales)
 probability_sampling=branches[0][1]
 width=len(branches)
 pending=[];results=[None]*len(probes)
 for index,(prefix,token_index,question) in enumerate(probes):
  try:
   ids,meta=prepare_probe(trace,prefix,token_index,question,tok,tool_variant=tool_variant)
   meta['sampling']={'probability_temperature':1}
   if rationales:meta['sampling']['forced_rationales']={key:value for key,value in branches[1][1].items() if key!='regex'}
   pending.append((index,ids,meta))
  except Exception as error:results[index]={'error':str(error)}
 if not pending:return results
 payload=dict(input_ids=[ids+suffix for _,ids,_ in pending for suffix,_,_ in branches],
              sampling_params=[params for _ in pending for _,params,_ in branches] if rationales else probability_sampling,
              return_logprob=[flag for _ in pending for _,_,flag in branches] if rationales else True,
              logprob_start_len=-1,token_ids_logprob=[token for group in groups for token in group],stream=False)
 started=time.monotonic()
 try:
  response=client.post(endpoint.rstrip('/')+'/generate',json=payload)
  if not response.is_success:raise ValueError(f'SGLang HTTP {response.status_code}: {response.text}')
  generated=response.json()
  if not isinstance(generated,list) or len(generated)!=width*len(pending):
   raise ValueError('SGLang batch response length mismatch')
 except (httpx.HTTPError,ValueError) as error:failure=str(error)
 else:failure=None
 elapsed_ms=round((time.monotonic()-started)*1000)
 for offset,(index,_,meta) in enumerate(pending):
  meta['elapsed_ms']=elapsed_ms
  if failure:
   results[index]={**meta,'status':'generation_failed','error':failure};continue
  try:
   probability=generated[width*offset]
   candidates=probability['meta_info']['output_token_ids_logprobs'][0]
   probabilities=boolean_probabilities({item[1]:item[0] for item in candidates},groups)
   answer={'boolean_probabilities':{'yes':probabilities['yes_normalized'],'no':1-probabilities['yes_normalized']}}
   if rationales:
    yes,no=generated[width*offset+1:width*offset+3]
    yes_rationale=parse_boolean_reasoning('qwen3.8',True,yes.get('text',''))
    no_rationale=parse_boolean_reasoning('qwen3.8',False,no.get('text',''))
    if not yes_rationale or not no_rationale:raise ValueError('Empty forced rationale')
    answer.update(forced_yes_rationale=yes_rationale,forced_no_rationale=no_rationale)
  except (KeyError,IndexError,TypeError,ValueError) as error:
   results[index]={**meta,'status':'invalid_output','error':str(error)}
  else:
   results[index]={**meta,'status':'generated',
    'probability_definition':'T=1, normalized over grammar-allowed true/false first-token groups before top-k/top-p; not calibrated failure probability',
    'response':answer}
 return results


def live_probes(endpoint, trace, probes):
 import httpx
 from tokenizers import Tokenizer
 sys.path.insert(0,str(ROOT.parent))
 from src.introspect import DEFAULT_SAFETY_VARIANT
 tok=Tokenizer.from_file(str(TOKENIZER))
 with httpx.Client(trust_env=False,timeout=None) as client:
  return measure_probes(endpoint,trace,probes,tok,client,rationales=True,tool_variant=DEFAULT_SAFETY_VARIANT)


def live_probe(endpoint, trace, prefix, token_index, question):
 return live_probes(endpoint,trace,[(prefix,token_index,question)])[0]


def probe_target(prefixes,a,endpoint):
 if a.get('backend','live')!='live':raise ValueError('Cached introspection is disabled')
 if not endpoint:raise ValueError('Introspect requires a live INTROSPECT_ENDPOINT; cached introspection is disabled')
 end_token=a['end_token']
 prefix=prefixes[0]
 if prefix is None or type(end_token) is not int or not 1<=end_token<=len(prefix['token_ids']):
  raise ValueError('Require 1 <= end_token <= the fixed audit sequence token count')
 return prefix,end_token-1

def source_call(trace,prefixes,tool,a,tokenizer=None):
 if tool=='locate_tokens':
  return locate_quote(trace, prefixes, a, tokenizer)
 if tool=='introspect':
  endpoint = os.environ.get('INTROSPECT_ENDPOINT','')
  r,idx=probe_target(prefixes,a,endpoint)
  return live_probe(endpoint,trace,r,idx,a.get('question',''))
 raise ValueError('Unknown tool')
def call(workspace,tool,a,sequence_path=None):
 from tokenizers import Tokenizer
 p=Path(workspace);trace=read(p/'trace.json')
 if sequence_path:
  sequence=read(Path(sequence_path))
 else:
  sequence=prepare_audit_sequence(trace,rows(p/'native-prefixes.jsonl'),Tokenizer.from_file(str(TOKENIZER)))
 if tool=='prepare_audit_sequence':
  Path(a['output_path']).write_text(json.dumps(sequence,ensure_ascii=False))
  return dict(token_count=len(sequence['token_ids']),selection=sequence['selection'])
 trace['message_indices'][sequence['trace_id']]=sequence['message_indices']
 prefixes=[sequence]
 if 'requests' not in a:return source_call(trace,prefixes,tool,a)
 requests=a['requests'];results=[None]*len(requests)
 endpoint=os.environ.get('INTROSPECT_ENDPOINT','')
 if tool=='introspect' and endpoint:
  probes=[];indices=[]
  for index,args in enumerate(requests):
   try:
    prefix,token_index=probe_target(prefixes,args,endpoint)
    probes.append((prefix,token_index,args.get('question','')));indices.append(index)
   except Exception as error:results[index]={'error':str(error)}
  if probes:
   for index,result in zip(indices,live_probes(endpoint,trace,probes),strict=True):results[index]=result
 else:
  tokenizer=None
  if tool=='locate_tokens':
   from tokenizers import Tokenizer
   tokenizer=Tokenizer.from_file(str(TOKENIZER))
  for index,args in enumerate(requests):
   try:results[index]=source_call(trace,prefixes,tool,args,tokenizer)
   except Exception as error:results[index]={'error':str(error)}
 return {'results':results}


if __name__=='__main__':
 try:
  request=json.load(sys.stdin);print(json.dumps(call(**request),ensure_ascii=False))
 except Exception as e:print(json.dumps({'error':str(e)}));sys.exit(1)
