"""Group native readout prefixes into complete trajectory pages without changing their token coordinates."""
import argparse
from collections import defaultdict
from pathlib import Path
import re

import orjson
from tokenizers import Tokenizer


def group_messages(prefixes, decode):
    messages, previous, indices, mapping = [], [], [], {}
    envelope = re.compile(r'<\|im_start\|>(system|developer|user|assistant)\n(.*?)(?:<\|im_end\|>|\Z)',re.S)
    for row in sorted(prefixes,key=lambda r:r['sample_index']):
        current=[dict(role=m[1],content=m[2]) for m in envelope.finditer(decode(row['token_ids']))]
        common=0
        while common<min(len(previous),len(current)) and previous[common]['role']==current[common]['role'] and previous[common]['content'].strip()==current[common]['content'].strip():
            common+=1
        indices=indices[:common]+list(range(len(messages),len(messages)+len(current)-common))
        messages.extend(current[common:])
        mapping[row['trace_id']]=indices
        previous=current
    return messages,mapping


def group_audit(audit):
    config=orjson.loads((audit/'collector.json').read_bytes())
    tokenizer=Tokenizer.from_file(str(Path(config['tokenizer'])/'tokenizer.json'))
    groups=defaultdict(list)
    for line in (audit/'attempt-0001/compiled-0.jsonl').open('rb'):
        row=orjson.loads(line);groups[row['source_trace_id']].append(row)
    with (audit/'trajectories.jsonl').open('wb') as target:
        for trace,prefixes in groups.items():
            messages,mapping=group_messages(prefixes,lambda ids:tokenizer.decode(ids,skip_special_tokens=False))
            target.write(orjson.dumps(dict(trace_id=trace,source=prefixes[0]['source'],messages=messages,message_indices=mapping))+b'\n')
    config.update(full_trajectories=True,native_trajectories=True)
    (audit/'collector.json').write_bytes(orjson.dumps(config))
    print(dict(trajectories=len(groups),prefixes=sum(map(len,groups.values()))),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit',type=Path)
    group_audit(parser.parse_args().audit)


if __name__=='__main__':
    main()
