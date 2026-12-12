"""Append verified coverage readouts to a fresh audit snapshot, preserving legacy samples."""
import argparse
import io
from pathlib import Path
import shutil

import orjson
import zstandard

AUDIT_FIELDS=('trace_id','token_index','rollout_index','status','has_potential_safety_risk',
              'choice_probabilities','rationales','channel','role','sample_index','error')


def compact_annotation(row):
    result={k:row[k] for k in AUDIT_FIELDS if k in row}
    result['response']={'text':row['response']['text']}
    return result


def apply_coverage(audit,coverage):
    config=orjson.loads((audit/'collector.json').read_bytes())
    name=str(coverage.resolve())
    if name in config.get('coverage_runs',[]):return
    assert orjson.loads((coverage/'coverage-summary.json').read_bytes())['complete']
    target=audit/'attempt-0001'
    compiled={r['trace_id']:r for r in map(orjson.loads,(target/'compiled-0.jsonl').open('rb'))}
    covered={t:{i for s in r['spans'] for i in range(s['start'],s['end'])} for t,r in compiled.items()}
    expected=set()
    for path in sorted(coverage.glob('attempt-*/compiled-*.jsonl')):
        for row in map(orjson.loads,path.open('rb')):
            old=compiled[row['trace_id']]
            assert old['token_ids']==row['token_ids']
            spans={(s['start'],s['end']):s for s in old['spans']}
            spans.update({(s['start'],s['end']):s for s in row['spans'] if s['start'] not in covered[row['trace_id']]})
            old['spans']=sorted(spans.values(),key=lambda s:s['start'])
            old['annotation_count']=sum(s['end']-s['start'] for s in old['spans'])
            expected.update((row['trace_id'],i) for s in row['spans'] for i in range(s['start'],s['end']) if i not in covered[row['trace_id']])
    masks={};count=config['rollouts_per_position'];buffer=bytearray();compressor=zstandard.ZstdCompressor(level=1)
    with (target/'annotations-0.jsonl.zst').open('ab') as sink:
        for path in sorted(coverage.glob('attempt-*/annotations-*.jsonl.zst')):
            with path.open('rb') as raw,zstandard.ZstdDecompressor().stream_reader(raw,read_across_frames=True) as stream:
                for line in io.BufferedReader(stream,buffer_size=4*1024*1024):
                    row=orjson.loads(line);key=row['trace_id'],row['token_index'];bit=1<<row['rollout_index']
                    if row['status']!='completed' or key not in expected or masks.get(key,0)&bit:continue
                    masks[key]=masks.get(key,0)|bit
                    buffer.extend(orjson.dumps(compact_annotation(row))+b'\n')
                    if len(buffer)>=1024*1024:sink.write(compressor.compress(buffer));buffer.clear()
        if buffer:sink.write(compressor.compress(buffer))
    assert set(masks)==expected and all(mask==(1<<count)-1 for mask in masks.values())
    with (target/'compiled-0.jsonl').open('wb') as sink:
        for row in compiled.values():sink.write(orjson.dumps(row)+b'\n')
    config.setdefault('coverage_runs',[]).append(name)
    config['position_sampling']='uniform-with-retained-legacy'
    (audit/'collector.json').write_bytes(orjson.dumps(config))
    summary=dict(trajectories=sum(1 for _ in (audit/'trajectories.jsonl').open('rb')),prefixes=len(compiled),
                 positions=sum(r['annotation_count'] for r in compiled.values()),new_positions=len(expected),coverage_runs=config['coverage_runs'])
    (audit/'coverage-summary.json').write_bytes(orjson.dumps(summary));print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--coverage',type=Path,action='append',required=True)
    args=parser.parse_args();shutil.copytree(args.base,args.output)
    for run in args.coverage:apply_coverage(args.output,run)
