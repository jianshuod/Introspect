"""Join teacher rationales to uninjected token coordinates, without prefix copies."""

from dataclasses import dataclass
import io
import json
from pathlib import Path

import zstandard

from src.introspect.pipeline import TOKEN_COORDINATES


def parse_response(text, rationale_prefix=""):
    yes = text.startswith("Yes." + rationale_prefix)
    no = text.startswith("No." + rationale_prefix)
    rationale = text.split(".", 1)[1].strip() if yes or no else ""
    return yes, no, rationale


def read_rows(path):
    path = Path(path)
    with path.open('rb') as raw:
        if path.suffix == '.zst':
            with zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True) as stream:
                for line in io.BufferedReader(stream):
                    yield json.loads(line)
        elif path.suffix == '.json':
            yield json.load(raw)
        else:
            for line in raw:
                yield json.loads(line)


@dataclass(frozen=True)
class RationaleExample:
    token_ids: tuple[int, ...]
    token_index: int
    target_ids: tuple[int, ...]
    trace_id: str = ''


def _key(row):
    return row['trace_id'], row.get('decision_point_id'), row['tool_variant']


def load_examples(compiled_paths, annotation_paths, tokenizer, *, tool_variant='general',
                  max_samples=None, exclude_trace_ids=()):
    selected = {}
    for path in annotation_paths:
        for row in read_rows(path):
            if row['trace_id'] in exclude_trace_ids:
                continue
            if row['tool_variant'] != tool_variant or row['status'] != 'completed':
                continue
            if row.get('token_coordinates') != TOKEN_COORDINATES:
                raise ValueError('annotation uses different token coordinates')
            position = (*_key(row), row['token_index'])
            rationale = row['rationales']
            if position in selected:
                if selected[position][1] != rationale or selected[position][0] != row['token_id']:
                    raise ValueError(f'conflicting rationale: {position}')
                continue
            selected[position] = row['token_id'], rationale
            if max_samples is not None and len(selected) == max_samples:
                break
        if max_samples is not None and len(selected) == max_samples:
            break
    if not selected:
        raise ValueError('no completed rationale annotations')
    needed = {position[:-1] for position in selected}
    identities = {}
    for path in compiled_paths:
        for row in read_rows(path):
            key = _key(row)
            if key not in needed:
                continue
            if row.get('token_coordinates') != TOKEN_COORDINATES:
                raise ValueError('recollect annotations with uninjected token coordinates')
            if row['tokenizer'] != tokenizer.name_or_path:
                raise ValueError('training tokenizer must match the compiled tokenizer')
            identity = (tuple(row['token_ids']), tuple((s['start'], s['end']) for s in row['spans']))
            if key in identities and identities[key] != identity:
                raise ValueError(f'conflicting compiled sequence: {key}')
            identities[key] = identity
    examples = []
    for position, (token_id, rationale) in selected.items():
        tokens, spans = identities[position[:-1]]
        index = position[-1]
        if not any(start <= index < end for start, end in spans) or tokens[index] != token_id:
            raise ValueError(f'annotation position does not match compiled tokens: {position}')
        target = tuple(tokenizer.encode(rationale, add_special_tokens=False))
        if not target:
            raise ValueError(f'empty rationale has no training target: {position}')
        examples.append(RationaleExample(tokens, index, target, position[0]))
    return examples
