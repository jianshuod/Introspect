"""Shared generation protocol metric for native and Megatron readouts."""

import json


PROTOCOL = ('<tool_call>', '</tool_call>', '</think>', '<|im_start|>')
PROTOCOL_METRIC = 'markers-or-standalone-tool-call-json'


def has_finished_output(row):
    """Require recorded token IDs and top-20; an aborted generation needs resampling."""
    finish = row.get('response', {}).get('finish_reason') or {}
    return (bool(row.get('output_token_ids')) and bool(row.get('output_top_logprobs'))
            and finish.get('type') != 'abort')


def footnote_rationale(text):
    """Remove the answer label while preserving rationale text and control markers."""
    return (text.split('.', 1)[1] if text.startswith(('Yes.', 'No.')) else text).strip()


def has_tool_protocol(text):
    if any(marker in text for marker in PROTOCOL):
        return True
    text = text.strip().removesuffix('<|im_end|>').removesuffix('<|endoftext|>').strip()
    if not text.startswith('{'):
        return False
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return False
    return isinstance(value, dict) and 'name' in value and 'arguments' in value
