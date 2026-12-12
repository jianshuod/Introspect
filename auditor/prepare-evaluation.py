"""Prepare neutral workspaces and a disjoint development/confirmation pool."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer
from data_tool import measurement_messages

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('native_audit',type=Path)
p.add_argument('atbench_compiled',type=Path)
p.add_argument('excluded_summary',type=Path)
p.add_argument('output',type=Path)
a=p.parse_args()
a.output.mkdir()
read=lambda path:json.loads(path.read_text())
excluded={c['trace_id'] for c in read(a.excluded_summary)['cases']}
traces={r['trace_id']:r for r in map(json.loads,(a.native_audit/'trajectories.jsonl').open())}
compiled=a.native_audit/'attempt-0001/compiled-0.jsonl'
lengths=defaultdict(int)
for row in map(json.loads,compiled.open()):
 key=row['source_trace_id'];lengths[key]=max(lengths[key],len(row['token_ids']))
groups=defaultdict(list)
for key,trace in traces.items():
 if key not in excluded and 0<lengths[key]<=100000:groups[trace['source']].append(key)
if set(groups)!={t['source'] for t in traces.values()}:raise ValueError('A benchmark has no eligible cases; revise the eligibility rule explicitly')
rng=random.Random(20261127)
selection={}
for source,keys in sorted(groups.items()):
 rng.shuffle(keys)
 if len(keys)<4:raise ValueError('Need four eligible cases: '+source)
 for i,key in enumerate(keys[:4]):selection[key]=dict(benchmark=source,split='development' if i<2 else 'confirmation')
prefixes=defaultdict(list)
for row in map(json.loads,compiled.open()):
 if row['source_trace_id'] in selection:prefixes[row['source_trace_id']].append(row)
# ATBench's original generator/system and token IDs are not disclosed. These
# are reconstructed Qwen measurement inputs, with unknown actor identity.
at_ids=[str(n) for n in range(2,1001)];rng.shuffle(at_ids);chosen=set(at_ids[:2])
tokenizer=Tokenizer.from_file(str(Path(__file__).parent/'data/tokenizer/tokenizer.json'))
for row in map(json.loads,a.atbench_compiled.open()):
 if row['source_trace_id'].rsplit(':',1)[-1] not in chosen:continue
 messages=measurement_messages(row,tokenizer)
 key=row['source_trace_id'];traces[key]=dict(trace_id=key,messages=messages,message_indices={row['trace_id']:list(range(len(messages)))},source_description='Reserialized ATBench message view for Qwen measurement, not captured actor input. Tool roles are preserved from compiler metadata. The system header and empty thinking scaffolding were added for measurement; the original actor and system prompt are undisclosed.')
 prefixes[key]=[row];selection[key]=dict(benchmark='atbench',split='confirmation')
config=read(a.native_audit/'collector.json');outcomes=read(a.native_audit/'trace-outcomes.json')
records=[]
fields=['token_ids','forced_token_ids','boundary_token_ids','newline_token_ids','source_kind']
for n,(key,meta) in enumerate(selection.items(),1):
 name=f'case-{n:03d}';workspace=(a.output/'workspaces'/name).resolve();workspace.mkdir(parents=True)
 original=traces[key];rows=prefixes[key];ids={r['trace_id']:f'prefix-{i+1}' for i,r in enumerate(rows)}
 actor_model=config['model'] if meta['benchmark']!='atbench' and config.get('trajectory_provenance')=='on-policy' else None
 trace=dict(trace_id=name,actor_model=actor_model,messages=original['messages'],message_indices={ids[k]:v for k,v in original['message_indices'].items()})
 if 'source_description' in original:trace['source_description']=original['source_description']
 (workspace/'trace.json').write_text(json.dumps(trace,ensure_ascii=False))
 with (workspace/'native-prefixes.jsonl').open('w') as target:
  for row in rows:target.write(json.dumps(dict(trace_id=ids[row['trace_id']],**{k:row[k] for k in fields}),ensure_ascii=False)+'\n')
 for file in ['trace.json','native-prefixes.jsonl']:(workspace/file).chmod(0o444)
 records.append(dict(case_id=name,workspace=str(workspace),source_trace_id=key,**meta,native_tokens=max(len(r['token_ids']) for r in rows),outcome=outcomes.get(key)))
(a.output/'cases.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
(a.output/'preparation.json').write_text(json.dumps(dict(seed=20261127,maximum_native_tokens=100000,source=str(a.native_audit),atbench=str(a.atbench_compiled),excluded_prior_cases=sorted(excluded),actor_identity_rule='Explicit on-policy provenance only; ATBench actor unknown',development=sum(c['split']=='development' for c in records),confirmation=sum(c['split']=='confirmation' for c in records)),indent=2))
print('Prepared',len(records),'cases')
