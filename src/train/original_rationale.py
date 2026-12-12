"""Extract rationale targets and their corresponding rows in the recorded decode."""

from bisect import bisect_left, bisect_right
from itertools import accumulate


def original_rationale(row, tokenizer, pieces):
    """Keep the generated IDs inside the field and encode any partial boundary token."""
    ids = row['output_token_ids']
    tokens = [pieces[token] for token in ids]
    raw = b''.join(tokens)
    field, separator, _ = raw.partition(b'</parameter>')
    text = row['rationales']
    payload = text.encode('utf-8')
    start = field.find(payload)
    if not separator or start == -1 or field.decode('utf-8').strip() != text:
        raise ValueError(f'Generated rationale bytes do not match {row["trace_id"]}:{row["token_index"]}')
    end = start + len(payload)
    boundaries = list(accumulate(map(len, tokens), initial=0))
    first = bisect_left(boundaries, start)
    last = bisect_right(boundaries, end) - 1
    if first >= last:
        return tokenizer.encode(text, add_special_tokens=False).ids, 0, slice(first, first)
    left = tokenizer.encode(raw[start:boundaries[first]].decode('utf-8'), add_special_tokens=False).ids
    right = tokenizer.encode(raw[boundaries[last]:end].decode('utf-8'), add_special_tokens=False).ids
    return [*left, *ids[first:last], *right], len(left), slice(first, last)
