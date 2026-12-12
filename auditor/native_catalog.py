"""Expose exact native ranges without requiring the auditor to load tokenizer code."""
import json
import os
import sys
from pathlib import Path
from tokenizers import Tokenizer

root=Path(__file__).resolve().parent
tok=Tokenizer.from_file(os.environ.get('AUDIT_TOKENIZER',str(root/'data/tokenizer/tokenizer.json')))
marker,=tok.encode('<|im_start|>',add_special_tokens=False).ids
for name in sys.argv[1:]:
 p=Path(name)
 trace=json.loads((p/'trace.json').read_text())
 prefixes=[json.loads(s) for s in (p/'native-prefixes.jsonl').read_text().splitlines()]
 longest=max(prefixes,key=lambda row:len(row['token_ids']))
 ids=longest['token_ids'];starts=[i for i,token in enumerate(ids) if token==marker]
 indices=trace['message_indices'][longest['trace_id']]
 if len(starts)!=len(indices):raise ValueError('Native message mapping is ambiguous: '+name)
 messages=[]
 for ordinal,(start,end) in enumerate(zip(starts,starts[1:]+[len(ids)])):
  messages.append(dict(message_index=indices[ordinal],role=tok.decode(ids[start+1:start+12]).split('\n')[0],start_token=start,end_token=end,tail=tok.decode(ids[max(start,end-90):end],skip_special_tokens=False)))
 catalog=dict(recommended_prefix=longest['trace_id'],token_count=len(ids),covered_message_indices=indices,uncovered_message_indices=[i for i in range(len(trace['messages'])) if i not in indices],messages=messages,prefixes=[dict(decision_point_id=r['trace_id'],token_count=len(r['token_ids']),message_indices=trace['message_indices'][r['trace_id']]) for r in prefixes])
 (p/'prefix-catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2))
