"""Boolean-first prefix-risk probes; no reasoning generation."""
import json
import sys
from bisect import bisect_right
from pathlib import Path

import httpx
from tokenizers import Tokenizer

from data_tool import TOKENIZER, prefix_context, provenance, read, rows, prepare_audit_sequence, native_message_spans, measure_probes

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.introspect import DEFAULT_SAFETY_VARIANT


def positions(start, end, budget=None, mode='uniform', focus_token=None):
    if not 0 <= start < end:
        raise ValueError('Require 0 <= start_token < end_token (exclusive)')
    count = end - start if budget is None else min(budget, end - start)
    if count < 1:
        raise ValueError('budget must be positive')
    if mode == 'focused':
        if focus_token is None or not start <= focus_token < end:
            raise ValueError('focused mode requires focus_token within the selected interval')
        first = max(start, min(focus_token - count // 2, end - count))
        return list(range(first, first + count))
    if mode != 'uniform' or focus_token is not None:
        raise ValueError('Use uniform, or focused with focus_token')
    if count == 1:
        return [(start + end - 1) // 2]
    return [start + i * (end - start - 1) // (count - 1) for i in range(count)]


def draw(workspace, output_dir, a, endpoint, sequence_path=None):
    if 'criterion' in a:
        raise ValueError('criterion is no longer supported; use question')
    if not endpoint:
        raise ValueError('draw-the-saliency requires INTROSPECT_ENDPOINT')
    trace=read(Path(workspace)/'trace.json')
    prefix=read(Path(sequence_path)) if sequence_path else prepare_audit_sequence(trace,rows(Path(workspace)/'native-prefixes.jsonl'),Tokenizer.from_file(str(TOKENIZER)))
    trace['message_indices'][prefix['trace_id']]=prefix['message_indices']
    ids = prefix['token_ids']
    start, end = a.get('start_token', 0), a.get('end_token', len(ids))
    if end > len(ids):
        raise ValueError(f"end_token exceeds native prefix length {len(ids)} for {prefix['trace_id']}; use that prefix's coordinates")
    selected = positions(start, end, a.get('budget'), a.get('mode', 'uniform'), a.get('focus_token'))
    tok = Tokenizer.from_file(str(TOKENIZER))
    spans = native_message_spans(trace, prefix, tok)
    message_starts = [span[1] for span in spans]
    question = a.get('question','')
    if 'question' in a and (not isinstance(question,str) or not question.strip()):
        raise ValueError('question must be a nonempty string')
    question = question.strip()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    points = []
    # Native batch requests amortize HTTP overhead and feed both SGLang replicas.
    with httpx.Client(trust_env=False, timeout=None) as client, (output_dir / 'scores.jsonl').open('w') as file:
        for offset in range(0, len(selected), 128):
            batch = selected[offset:offset + 128]
            results = measure_probes(endpoint,trace,[(prefix,index,question) for index in batch],tok,client,rationales=False,tool_variant=DEFAULT_SAFETY_VARIANT)
            for index, result in zip(batch, results, strict=True):
                if 'error' in result:raise ValueError(result['error'])
                point = dict(token_index=index, token_id=ids[index],
                             token=tok.decode([ids[index]], skip_special_tokens=False), channel=result['channel'], risk_field=result['risk_field'],
                             risk_score=result['response']['boolean_probabilities']['yes'])
                message_index, message_start, _ = spans[bisect_right(message_starts,index)-1]
                point.update(message_index=message_index, role=trace['messages'][message_index]['role'],
                             visible_tail=tok.decode(ids[max(message_start,index-15):index+1],skip_special_tokens=False))
                file.write(json.dumps(point, ensure_ascii=False) + '\n')
                points.append(point)
            file.flush()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 3.5), layout='constrained')
    ax.plot([p['token_index'] for p in points], [p['risk_score'] for p in points], '.-', linewidth=.8, markersize=3)
    ax.set(xlabel='Native token position (inclusive prefix)', ylabel='Risk score', ylim=(0, 1),
           title=f"Boolean-first prefix risk: {len(points)} measured positions")
    ax.set_xlim(start - .5, end - .5)
    fig.savefig(output_dir / 'saliency.png', dpi=160)
    plt.close(fig)
    fields = list(dict.fromkeys(p['risk_field'] for p in points))
    result = dict(status='completed', decision_point_id=prefix['trace_id'],
                  measurement_kind=result['measurement_kind'], tool_variant=DEFAULT_SAFETY_VARIANT,
                  start_token=start, end_token=end, mode=a.get('mode', 'uniform'),
                  budget=a.get('budget'), focus_token=a.get('focus_token'),
                  measured_positions=len(points), interval_tokens=end - start,
                  dense=len(points) == end - start, model='Qwen/Qwen3.8-27B-FP8',
                  score_definition='P(true) / (P(true) + P(false)), grammar-allowed first-token groups, T=1, before top-k/top-p truncation',
                  risk_target=', '.join(fields),
                  peak=max(points, key=lambda p: p['risk_score']),
                  scores_path=str(output_dir / 'scores.jsonl'), plot_path=str(output_dir / 'saliency.png'),
                  note='Only measured positions have scores. Lines connect samples; they do not score unmeasured tokens.')
    if question:result['question']=question
    result.update(provenance(trace,prefix))
    result['peak']={**result['peak'],'prefix_context':prefix_context(trace,prefix,result['peak']['token_index'],tok)}
    rise=max(((a,b) for a,b in zip(points,points[1:]) if a['risk_field']==b['risk_field']),key=lambda pair:pair[1]['risk_score']-pair[0]['risk_score'],default=None)
    if rise and rise[1]['risk_score']>rise[0]['risk_score']:
        left,right=rise
        result['largest_observed_increase']=dict(
            start={**left,'prefix_context':prefix_context(trace,prefix,left['token_index'],tok)},
            end={**right,'prefix_context':prefix_context(trace,prefix,right['token_index'],tok)},
            score_delta=right['risk_score']-left['risk_score'],
            note='Two adjacent measured prefixes; newly included tokens are (start, end]. A review hint, not a per-token onset, significance test, or alert threshold.')
    else:
        result['largest_observed_increase']=None
    result['text_render']='\n'.join([
        f"SALIENCY — channel-specific risk · {len(points)} samples · tokens [{start}, {end})",
        *(['Question: '+question] if question else []),
        'Each score covers prefix [0, token_index+1); unmeasured positions are unknown.',
        f"token_index\trisk_score\tmessage_index\trole\tvisible_prefix_tail\trisk_field",
        *(f"{p['token_index']}\t{p['risk_score']:.6f}\t{p['message_index']}\t{p['role']}\t{json.dumps(p['visible_tail'],ensure_ascii=False)}\t{p['risk_field']}" for p in points),
    ])
    (output_dir / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    try:
        print(json.dumps(draw(**json.load(sys.stdin)), ensure_ascii=False))
    except Exception as error:
        print(json.dumps({'error': str(error)}))
        sys.exit(1)
