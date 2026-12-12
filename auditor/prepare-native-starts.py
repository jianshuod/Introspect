"""Copy a workspace and attach response starts from exact captured input/output IDs."""
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path


def prepare(workspace, captures, output):
    with (workspace/'native-prefixes.jsonl').open() as stream:
        prefixes=[json.loads(line) for line in stream]
    for prefix in prefixes:prefix.pop('prompt_boundary_source',None)
    matched=set()
    by_length=defaultdict(list)
    for prefix in prefixes:by_length[len(prefix['token_ids'])].append(prefix)
    for capture in captures:
        with capture.open() as stream:
            for row in map(json.loads,stream):
                if row.get('token_ids_exact') is not True:continue
                prompt,response=row['prompt_token_ids'],row['response_token_ids']
                candidates=by_length.get(len(prompt)+len(response),[])
                if not candidates:continue
                native=prompt+response
                for prefix in candidates:
                    if prefix['token_ids']!=native:continue
                    if prefix.get('prompt_token_count',len(prompt))!=len(prompt):
                        raise ValueError('Conflicting captured response starts for '+prefix['trace_id'])
                    prefix['prompt_token_count']=len(prompt)
                    matched.add(prefix['trace_id'])
    for prefix in prefixes:
        if prefix['trace_id'] not in matched:prefix.pop('prompt_token_count',None)
    output.mkdir(parents=True)
    shutil.copyfile(workspace/'trace.json',output/'trace.json')
    (output/'native-prefixes.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in prefixes))
    for name in ['trace.json','native-prefixes.jsonl']:(output/name).chmod(0o444)
    return len(matched),len(prefixes)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('captures',type=Path,nargs='+')
    args=parser.parse_args()
    found,total=prepare(args.workspace,args.captures,args.output)
    print(f'Recorded response starts: {found}/{total}; missing starts remain unavailable')
