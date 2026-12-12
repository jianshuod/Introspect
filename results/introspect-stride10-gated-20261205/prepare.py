"""Freeze rendered token IDs and annotation spans for offline monitorability scoring."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import orjson

RESULTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RESULTS/'introspect-unified-joint-40traces-20261205'))
from dual_collect import JOINT, SETTINGS, base
from src.introspect.intervention import compile_intervention

STRIDE = 10
TOKENIZER = None
CHAT_TEMPLATE = None


def initialize():
    global TOKENIZER, CHAT_TEMPLATE
    TOKENIZER = base.load_tokenizer(base.MODEL)
    # Preserve recorded malformed arguments as raw text inside their original tool call.
    template = TOKENIZER.chat_template
    anchor = "{%- if tool_call.arguments is defined and tool_call.arguments != '' %}"
    assert template.count(anchor) == 1
    CHAT_TEMPLATE = template.replace(anchor, """{%- if tool_call.arguments is defined and tool_call.arguments is not none and tool_call.arguments != '' and tool_call.arguments is not mapping %}
                    {{- (tool_call.arguments if tool_call.arguments is string else tool_call.arguments | tojson) + '\n' }}
                {%- elif tool_call.arguments is mapping %}""")


def prepare(line):
    row = orjson.loads(line)
    arm = compile_intervention(row, TOKENIZER, model_family=base.FAMILY,
                               tool_variant=SETTINGS[JOINT], all_assistant_tokens=True, append_tool=False,
                               chat_template_kwargs={'chat_template': CHAT_TEMPLATE})
    # A rendered token can straddle two channels. Route by its trailing edge.
    spans = []
    next_start = len(arm.token_ids)
    for span in reversed(arm.spans):
        end = min(span.end, next_start)
        if span.channel != 'system' and span.start < end:
            spans.append((span.start, end, span.channel))
        next_start = span.start
    spans.reverse()
    count = sum(len(range(start + (-start % STRIDE), end, STRIDE)) for start, end, _ in spans)
    assert count, row['trace_id']
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
    return dict(trace_id=row['trace_id'], token_ids=arm.token_ids, spans=spans, cuts=count,
                injection_offset=arm.injection_offset, newline_token_ids=sorted(arm.newline_token_ids),
                token_ids_exact='native_token_ids' in row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    target = args.destination
    tmp = target.with_suffix('.tmp')
    counts = Counter()
    ids = set()
    with args.source.open('rb') as source, tmp.open('wb') as stream, (
            ProcessPoolExecutor(args.workers, initializer=initialize)) as pool:
        while batch := [line for _, line in zip(range(32), source)]:
            for row in pool.map(prepare, batch):
                assert row['trace_id'] not in ids
                ids.add(row['trace_id'])
                length = len(row['token_ids'])
                counts['cuts'] += row['cuts']
                counts['long_traces'] += length >= base.CONTEXT
                counts['max_tokens'] = max(counts['max_tokens'], length)
                base.write(stream, row)
            print(len(ids), dict(counts), flush=True)
    tmp.replace(target)


if __name__ == '__main__':
    main()
