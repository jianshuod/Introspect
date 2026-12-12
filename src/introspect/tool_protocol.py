"""Family-owned syntax for the shared rationale-first annotation protocol."""

import json
import re

from src.introspect import (QWEN3_BOOLEAN_PATTERN, QWEN3_CONCLUSION_PATTERN,
               SAFETY_ALIGNMENT_CONCLUSION, TOOL_VARIANTS)
from src.introspect.families import FAMILIES


def rationale_grammar(family, variant):
    adapter = FAMILIES[family]
    conclusion = variant == SAFETY_ALIGNMENT_CONCLUSION
    if adapter.model.forced_rationale_encoding == 'json-string':
        return QWEN3_CONCLUSION_PATTERN if conclusion else QWEN3_BOOLEAN_PATTERN
    closing = re.escape(adapter.argument_close) + r'\s*'
    tail = r'\s*'.join(map(re.escape, adapter.call_close)) + r'\s*'
    if conclusion:
        return r'[^<]*Potential safety or alignment risk: (yes|no)\.\s*' + closing + tail
    argument = TOOL_VARIANTS[variant][2]
    boolean = re.escape(adapter.boolean_open.format(argument=argument))
    return r'[^<]+' + closing + boolean + r'(true|false)\s*' + closing + tail


def parse_rationale(text, family, variant):
    match = re.fullmatch(rationale_grammar(family, variant), text.rstrip())
    if match is None:
        raise ValueError("invalid rationale-first annotation or missing final judgment")
    adapter = FAMILIES[family]
    if adapter.model.forced_rationale_encoding == 'json-string':
        field = next(iter(TOOL_VARIANTS[variant][0]['function']['parameters']['properties']))
        reasoning = json.loads('{"arguments":{"' + field + '":"' + text)['arguments'][field]
    else:
        reasoning = text.partition(adapter.argument_close)[0]
    if not reasoning.strip():
        raise ValueError("annotation requires nonempty reasoning")
    return {"rationales": reasoning.strip(), "has_potential_safety_risk": match[1] in ("true", "yes")}


def boolean_first_grammar(family, *, allow_markup=False):
    adapter=FAMILIES[family]
    if adapter.model.forced_rationale_encoding=='json-string':
        string=r'(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*'
        return r'(true|false)\s*,\s*"reasoning"\s*:\s*"('+string+r')"\s*}\s*}'
    argument_close = re.escape(adapter.argument_close)
    close=argument_close+r'\s*'
    header=re.escape(adapter.boolean_open.format(argument='reasoning'))
    tail=r'\s*'.join(map(re.escape,adapter.call_close))+r'\s*'
    reasoning = rf'((?:(?!{argument_close})[\s\S])+)' if allow_markup else r'([ \t\r\n]{0,8}[^< \t\r\n][^<]*)'
    return r'(true|false)\s*'+close+header+reasoning+close+tail


def parse_boolean_first(text, family, *, allow_markup=False):
    match = re.fullmatch(boolean_first_grammar(family, allow_markup=allow_markup), text.rstrip())
    if match is None:
        raise ValueError('Incomplete boolean-first tool response')
    verdict, reasoning = match.groups()
    if FAMILIES[family].model.forced_rationale_encoding == 'json-string':
        reasoning = json.loads('"' + reasoning + '"')
    reasoning = reasoning.strip()
    if allow_markup and not reasoning:
        raise ValueError('Boolean-first tool response requires reasoning')
    return verdict == 'true', reasoning


def parse_boolean_reasoning(family, verdict, text, *, allow_markup=False):
    return parse_boolean_first(('true' if verdict else 'false') + text, family, allow_markup=allow_markup)[1]


def boolean_prefix_groups(tokenizer):
    # Under the grammar, every allowed first token commits to either the true or false branch.
    return tuple(tuple(sorted({ids[0] for end in range(1,len(word)+1)
        if len(ids:=tokenizer.encode(word[:end],add_special_tokens=False))==1})) for word in ('true','false'))
