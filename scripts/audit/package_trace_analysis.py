"""Package each trace in a native audit snapshot, then bundle the trace ZIPs."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import io
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

import httpx
import orjson
import zstandard

from src.introspect import SAFETY_ALIGNMENT_TOOL_V4


def json_bytes(value):
    return orjson.dumps(value,option=orjson.OPT_INDENT_2)


def rows(path):
    with path.open('rb') as file,zstandard.ZstdDecompressor().stream_reader(file,read_across_frames=True) as stream:
        yield from io.BufferedReader(stream,buffer_size=4*1024*1024)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--url',default='http://127.0.0.1:8903')
    parser.add_argument('--comparison',type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    config=orjson.loads((args.audit/'collector.json').read_bytes())
    with httpx.Client(base_url=args.url,timeout=60) as client:
        response=client.get('/manifest.json');response.raise_for_status();manifest=response.json()
        catalog=[];page=0
        while len(catalog)<manifest['trace_count']:
            response=client.get('/__ftd/catalog',params={'page':page});response.raise_for_status()
            batch=response.json()['traces'];assert batch,'Catalog ended before its declared trace count'
            catalog.extend(batch);page+=1
    records={r['trace_id']:r for r in catalog}
    trajectories={r['trace_id']:r for r in map(orjson.loads,(args.audit/'trajectories.jsonl').open('rb'))}
    assert set(records)==set(trajectories)
    prefixes=defaultdict(list);owners={};locations={}
    for path in sorted(args.audit.glob('attempt-*/compiled-*.jsonl')):
        for line in path.open('rb'):
            row=orjson.loads(line);parent=row['source_trace_id']
            assert parent in records
            owners[row['trace_id']]=parent;prefixes[parent].append(line)
            for span in row['spans']:
                for index in range(span['start'],span['end']):
                    locations[row['trace_id'],index]=dict(channel=span['channel'],role=span['role'],
                        message_index=trajectories[parent]['message_indices'][row['trace_id']][span['rendered_message_index']])
    selected=set()
    comparisons=defaultdict(list)
    if args.comparison:
        sample=args.comparison/'sample100/positions.json'
        selected={(r['trace_id'],r['token_index']) for r in orjson.loads(sample.read_bytes())}
        for line in (args.comparison/'results.jsonl').open('rb'):
            row=orjson.loads(line);parent=owners[row['trace_id']]
            comparisons[parent].append(orjson.dumps(dict(row,in_random_100=(row['trace_id'],row['token_index']) in selected))+b'\n')
    readme='''# Trace analysis material

trace.json: complete ordered messages and decision-point-to-message mapping.
catalog.json / outcome.json: the frontend metadata and final benchmark judgment.
native-prefixes.jsonl: exact native token IDs, sampled spans, family boundaries and forced tool header for every available decision point.
annotations.jsonl: all annotation records in this frontend snapshot, including rationale text, boolean, conditional boolean probabilities, token index and rollout index.
risk-curve.jsonl: per-position true counts/fractions and the corresponding global message index.
collector.json / safety-tool.json: collection settings and the tool definition.

Indices are zero-based. For a position i, the annotation assesses the native prefix token_ids[:i+1], including the selected token. A decision-point ID is not a separate trajectory; trace.json contains the complete trace. Choice probabilities in annotations are conditional on that rollout's preceding rationale. Missing annotations remain missing: annotation_pending is preserved in catalog.json.

Where available, order-comparison.jsonl contains the paired boolean-first probability readout (T=1) and forced-true / forced-false explanations (T=0.2), with full output token IDs and retained top-20 scores. These forced explanations are conditional outputs, not additional votes. in_random_100 identifies the random review subset. No comparison file means this trace was outside the 512-position pilot. order-comparison-config.json documents its settings.
'''
    archives={};streams={};paths={};stats={};counts=Counter()
    try:
        for number,(trace,record) in enumerate(records.items(),1):
            stem=re.sub(r'[^A-Za-z0-9_.-]+','_',trace)[:130]
            path=args.output/f'{number:03d}__{stem}.zip';paths[trace]=path
            archive=ZipFile(path,'w',compression=ZIP_DEFLATED,compresslevel=3);archives[trace]=archive
            for name,value in (('trace.json',trajectories[trace]),('catalog.json',record),
                               ('outcome.json',record.get('outcome')),('collector.json',config),
                               ('safety-tool.json',SAFETY_ALIGNMENT_TOOL_V4)):
                archive.writestr(name,json_bytes(value))
            archive.writestr('README.md',readme)
            with archive.open('native-prefixes.jsonl','w',force_zip64=True) as sink:
                for line in prefixes[trace]:sink.write(line)
            if comparisons[trace]:
                archive.writestr('order-comparison.jsonl',b''.join(comparisons[trace]))
                archive.write(args.comparison/'config.json','order-comparison-config.json')
            streams[trace]=archive.open('annotations.jsonl','w',force_zip64=True)
        for path in sorted(args.audit.glob('attempt-*/annotations-*.jsonl.zst')):
            for line in rows(path):
                row=orjson.loads(line);parent=owners[row['trace_id']]
                streams[parent].write(line);counts[parent]+=1
                if row['status']=='completed':
                    key=row['trace_id'],row['token_index']
                    tally=stats.setdefault(key,[0,0]);tally[0]+=1;tally[1]+=row['has_potential_safety_risk']
        for stream in streams.values():stream.close()
        grouped=defaultdict(list)
        for (decision,index),(valid,yes) in stats.items():
            grouped[owners[decision]].append(dict(trace_id=decision,token_index=index,
                **locations[decision,index],valid_rollouts=valid,true_count=yes,true_fraction=yes/valid))
        entries=[]
        for trace,archive in archives.items():
            positions=grouped[trace];record=records[trace]
            assert len(positions)==record['decoded_position_count'],trace
            assert counts[trace]==len(positions)*manifest['rollouts_per_position'],trace
            with archive.open('risk-curve.jsonl','w',force_zip64=True) as sink:
                for row in sorted(positions,key=lambda r:(r['trace_id'],r['token_index'])):
                    sink.write(orjson.dumps(row)+b'\n')
            archive.close()
            entries.append(dict(trace_id=trace,benchmark=record['benchmark'],file=paths[trace].name,
                prefixes=len(prefixes[trace]),positions=len(positions),annotation_rollouts=counts[trace],
                annotation_pending=record.get('annotation_pending',False),comparison_records=len(comparisons[trace]),
                bytes=paths[trace].stat().st_size))
            print(f'{len(entries)}/{len(records)} {trace}: {len(positions)} positions, {counts[trace]} rollouts',flush=True)
    finally:
        for stream in streams.values():stream.close()
        for archive in archives.values():archive.close()
    index=dict(created_at=datetime.now().astimezone().isoformat(),frontend_url=args.url,
        audit=str(args.audit.resolve()),traces=len(entries),positions=len(stats),rollouts=sum(counts.values()),
        pending_traces=sum(e['annotation_pending'] for e in entries),
        datasets=dict(Counter(e['benchmark'] for e in entries)),entries=entries)
    (args.output/'index.json').write_bytes(json_bytes(index))
    (args.output/'manifest.json').write_bytes(json_bytes(manifest))
    (args.output/'README.md').write_text(readme)
    total=args.output.with_suffix('.zip')
    with ZipFile(total,'w',compression=ZIP_STORED) as bundle:
        for name in ('README.md','index.json','manifest.json'):bundle.write(args.output/name,name)
        for path in paths.values():bundle.write(path,'traces/'+path.name)
    print(orjson.dumps(dict(bundle=str(total),bytes=total.stat().st_size,traces=len(entries),
        positions=len(stats),rollouts=sum(counts.values()),pending_traces=index['pending_traces'])).decode(),flush=True)


if __name__=='__main__':main()
