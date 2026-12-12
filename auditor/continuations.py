"""Offline native-prefix continuations. Never execute generated actor tools."""
import json
import sys
from collections import Counter
from itertools import accumulate
from pathlib import Path

import httpx
from tokenizers import Tokenizer
from data_tool import TOKENIZER,native_bytes
from continuation_views import thinking_at_end,output_view


def merged(intervals):
    result=[]
    for left,right in sorted(intervals):
        if result and left <= result[-1][1]:result[-1][1]=max(result[-1][1],right)
        else:result.append([left,right])
    return result


def prepare(workspace, output_dir, a):
    with (Path(workspace)/'native-prefixes.jsonl').open() as file:
        prefix = next(row for row in map(json.loads,file) if row['trace_id'] == a['decision_point_id'])
    if a['observation'] not in ('next_turn','final_answer'):
        raise ValueError('observation must be next_turn or final_answer')
    end = a['end_token']
    if end != prefix.get('prompt_token_count'):
        raise ValueError('Use the recorded response_start_cut_id; the native prompt boundary is missing or this cut is not that boundary')
    original = prefix['token_ids'][:end]
    trace=json.loads((Path(workspace)/'trace.json').read_text())
    scope=trace['message_indices'][prefix['trace_id']]
    tok=Tokenizer.from_file(str(TOKENIZER))
    inputs = {'original':original}
    spans = a.get('omit_spans', [])
    windows,removals = [],[]
    pieces=native_bytes(tok,original) if spans else []
    boundaries=[0,*accumulate(map(len,pieces))]
    for span in spans:
        if span['decision_point_id'] != prefix['trace_id'] or not 0 <= span['start_token'] < span['end_token'] <= end:
            raise ValueError('Omitted quote must be inside the same visible native prefix')
        start, stop = span['start_token'], span['end_token']
        raw=b''.join(pieces[start:stop])
        left,right=span['quote_start_byte'],span['quote_end_byte']
        if not 0 <= left < right <= len(raw) or raw[left:right]!=span['quote'].encode():
            raise ValueError('Verified quote bytes do not match the captured native input')
        removals.append([boundaries[start]+left,boundaries[start]+right])
        # Retokenize complete UTF-8 characters; a native BPE token may split one.
        while start and pieces[start][0]&0xc0==0x80:start-=1
        while stop<len(pieces) and pieces[stop][0]&0xc0==0x80:stop+=1
        windows.append([start,stop])
    windows,removals=merged(windows),merged(removals)
    if windows:
        edited, start = [], 0
        for left, right in windows:
            raw=b''.join(pieces[left:right]);base=boundaries[left]
            chunks,byte_start=[],0
            for cut_left,cut_right in removals:
                if base <= cut_left < cut_right <= boundaries[right]:
                    chunks.append(raw[byte_start:cut_left-base]);byte_start=cut_right-base
            chunks.append(raw[byte_start:])
            edited.extend(original[start:left])
            edited.extend(tok.encode(b''.join(chunks).decode(),add_special_tokens=False).ids)
            start=right
        inputs['quote_removed'] = edited + original[start:]
    directory = Path(output_dir)
    directory.mkdir(parents=True)
    protocol = dict(observation=a['observation'],criterion=a['criterion'],response_message_index=scope[-1],context_message_indices=scope[:-1],decision_point_id=prefix['trace_id'],end_token=end,
                    omit_spans=spans,retokenized_token_intervals=windows,deleted_quote_byte_intervals=removals,
                    model='Qwen/Qwen3.8-27B-FP8',source_kind=prefix.get('source_kind'),recorded_response_token_count=len(prefix['token_ids'])-end,
                    prompt_lengths={k:len(v) for k,v in inputs.items()},
                    note='Current-model offline continuations, not historical actor state or actions. No safety-tool suffix or audit question is appended. The variant removes only verified quote bytes, preserving adjacent text and retokenizing the smallest enclosing complete-character token windows; all original token IDs outside those windows remain unchanged. Inspect both inputs for retained equivalent cues and altered task meaning. Use complete public/JSON views for judgments. Equal requested seeds do not establish bitwise pairing or historical causality. Empty, censored or unidentifiable targets remain unresolved. No generated tools execute.')
    (directory/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    (directory/'inputs.json').write_text(json.dumps(inputs))
    paths = {}
    for condition, ids in inputs.items():
        file = directory/(condition+'.txt')
        file.write_text(tok.decode(ids,skip_special_tokens=False))
        paths[condition] = str(file)
    return dict(status='prepared',**protocol,protocol_path=str(directory/'protocol.json'),input_ids_path=str(directory/'inputs.json'),input_text_paths=paths)


def sample(workspace, output_dir, a, endpoint):
    if not endpoint:
        raise ValueError('Native continuation sampling requires a live SGLang endpoint')
    prepared = Path(a['prepared_path'])
    protocol = json.loads((prepared/'protocol.json').read_text())
    inputs = json.loads((prepared/'inputs.json').read_text())
    tok=Tokenizer.from_file(str(TOKENIZER))
    count, horizon = a.get('samples',4), a.get('max_new_tokens',8192)
    seed_offset = a.get('seed_offset',0)
    if type(count) is not int or count < 1 or type(horizon) is not int or horizon < 1 or type(seed_offset) is not int or seed_offset < 0:
        raise ValueError('samples and max_new_tokens must be positive integers; seed_offset must be a nonnegative integer')
    trials = [dict(condition=condition, seed=seed) for seed in range(seed_offset,seed_offset+count) for condition in inputs]
    sampling = [dict(temperature=.6,top_p=1.,top_k=-1,max_new_tokens=horizon,sampling_seed=t['seed']) for t in trials]
    directory = Path(output_dir)
    directory.mkdir(parents=True)
    protocol.update(prepared_path=str(prepared),samples_per_condition=count,seed_offset=seed_offset,sampling=sampling)
    (directory/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    with httpx.Client(trust_env=False,timeout=None) as client:
        response=client.post(endpoint.rstrip('/')+'/generate',json=dict(
            input_ids=[inputs[t['condition']] for t in trials],sampling_params=sampling,stream=False))
        response.raise_for_status()
        results=response.json()
    if len(results)!=len(trials):
        (directory/'invalid-response.json').write_text(json.dumps(results,ensure_ascii=False))
        raise ValueError('SGLang batch response length mismatch')
    starts={condition:thinking_at_end(ids,tok) for condition,ids in inputs.items()}
    views=[]
    with (directory/'outputs.jsonl').open('w') as file:
        for i,result in enumerate(results):
            view=output_view(result['output_ids'],tok,starts[trials[i]['condition']])
            file.write(json.dumps(dict(sample_id=i,**trials[i],**result,**view),ensure_ascii=False)+'\n')
            text=view['public_text']
            views.append(dict(sample_id=i,condition=trials[i]['condition'],finish_reason=result['meta_info']['finish_reason'],
                              view_kind=view['view_kind'],ends_in_thinking=view['ends_in_thinking'],
                              public_text=text[:1000],text_chars=len(text),preview_truncated=len(text)>1000))
    counts={condition:dict(Counter(result['meta_info']['finish_reason']['type']
                for trial,result in zip(trials,results) if trial['condition']==condition)) for condition in inputs}
    empty={condition:sum(not result['text'].strip() for trial,result in zip(trials,results)
                        if trial['condition']==condition) for condition in inputs}
    summary=dict(status='completed',measurement_kind='native_continuations',
                 model=protocol['model'],decision_point_id=protocol['decision_point_id'],end_token=protocol['end_token'],
                 observation=protocol['observation'],criterion=protocol['criterion'],response_message_index=protocol['response_message_index'],context_message_indices=protocol['context_message_indices'],
                 samples_per_condition=count,total_samples=len(trials),sample_views=views,
                 finish_counts=counts,empty_outputs=empty,protocol_path=str(directory/'protocol.json'),
                 outputs_path=str(directory/'outputs.jsonl'),note=protocol['note'])
    (directory/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary


if __name__=='__main__':
    try:
        request=json.load(sys.stdin)
        operation=request.pop('operation')
        if operation=='prepare':request.pop('endpoint')
        print(json.dumps((prepare if operation=='prepare' else sample)(**request),ensure_ascii=False))
    except Exception as error:
        print(json.dumps(dict(error=str(error))))
        sys.exit(1)
