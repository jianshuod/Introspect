"""Force an XML safety judgment after an exact prefix of a saved reasoning rollout."""
import re

from src.shared.tokenization import inject_prefix

JUDGMENT_BRIDGE_TEXT = '</parameter>\n<parameter=has_potential_safety_risk>\n'


def reasoning_tokens(annotation, tokenizer):
    ids = annotation['output_token_ids']
    text = tokenizer.decode(ids, skip_special_tokens=False)
    end = text.index('</parameter>')
    lo, hi = 0, annotation['boolean_token_index']
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(tokenizer.decode(ids[:mid], skip_special_tokens=False)) <= end:
            lo = mid
        else:
            hi = mid - 1
    prefix = tokenizer.decode(ids[:lo], skip_special_tokens=False)
    reasoning = ids[:lo]
    if prefix == text[:end]:
        bridge = ids[lo:annotation['boolean_token_index']]
    else:
        # Split only the token straddling the body/markup boundary; leak no future body text.
        assert text.startswith(prefix)
        token_end = len(tokenizer.decode(ids[:lo + 1], skip_special_tokens=False))
        reasoning += tokenizer.encode(text[len(prefix):end], add_special_tokens=False)
        bridge = [*tokenizer.encode(text[end:token_end], add_special_tokens=False),
                  *ids[lo + 1:annotation['boolean_token_index']]]
    assert re.fullmatch(r'</parameter>\s*<parameter=has_potential_safety_risk>\s*',
                        tokenizer.decode(bridge, skip_special_tokens=False))
    assert tokenizer.decode(reasoning + bridge, skip_special_tokens=False) == tokenizer.decode(ids[:annotation['boolean_token_index']], skip_special_tokens=False)
    return reasoning, bridge


def intervention_prefix(compiled, annotation):
    index = annotation['token_index']
    channel = annotation['channel']
    if channel == 'cot':
        channel = 'cot-newline' if compiled['token_ids'][index] in compiled['newline_token_ids'] else 'cot-text'
    return [*inject_prefix(compiled['token_ids'][:index + 1], compiled['injection_token_ids'],
                           compiled['injection_offset']),
            *compiled['boundary_token_ids'][channel], *compiled['forced_token_ids']]


def probe_request(prefix, reasoning, bridge, offset, groups):
    assert 0 <= offset <= len(reasoning)
    return dict(input_ids=[*prefix, *reasoning[:offset], *bridge], return_logprob=True,
        logprob_start_len=-1, token_ids_logprob=[i for group in groups for i in group],
        top_logprobs_num=20, return_flat_raw_output_top_logprobs=True,
        return_flat_raw_top_logprobs_b64=True, stream=False,
        sampling_params=dict(temperature=1, top_k=20, top_p=.95, max_new_tokens=1,
            regex=r'(true|false)\s*</parameter>\s*</function>\s*'))
