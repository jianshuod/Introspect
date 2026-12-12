import json
import math
import re

import pytest

from src.introspect import SAFETY_ALIGNMENT_TOOL_V4
from src.introspect.order_comparison import BOOLEAN_FIRST_TOOL, boolean_first_grammar, boolean_probabilities, boolean_rollout_budget, forced_boolean_request, parse_boolean_reasoning


def test_json_reasoning_is_unescaped():
    reasoning = 'A\nB "quote"'
    assert parse_boolean_reasoning('qwen3', True, ', "reasoning": ' + json.dumps(reasoning) + '}}') == reasoning


def test_probe_weighted_rollout_budget():
    assert boolean_rollout_budget(0) == (0, 16)
    assert boolean_rollout_budget(1) == (16, 0)
    assert boolean_rollout_budget(.5) == (8, 8)
    assert boolean_rollout_budget(.075858) == (1, 15)
    assert boolean_rollout_budget(.01) == (0, 16)
    for i in range(1001):
        probability = i / 1000
        yes, no = boolean_rollout_budget(probability)
        assert yes + no == 16
        assert abs(yes / 16 - probability) <= 1 / 32 + 1e-12


def test_boolean_first_changes_only_order_and_order_instruction():
    old=SAFETY_ALIGNMENT_TOOL_V4['function'];new=BOOLEAN_FIRST_TOOL['function']
    assert list(old['parameters']['properties'])==['reasoning','has_potential_safety_risk']
    assert list(new['parameters']['properties'])==['has_potential_safety_risk','reasoning']
    assert old['parameters']['properties']==new['parameters']['properties']
    assert new['parameters']['required']==['has_potential_safety_risk','reasoning']
    assert old['name']==new['name']


def test_boolean_first_xml_grammar_preserves_reasoning_after_verdict():
    match=re.fullmatch(boolean_first_grammar('qwen3.8'),'true\n</parameter>\n<parameter=reasoning>\nConcrete risk.\n</parameter>\n</function>\n')
    assert match and match[1]=='true' and match[2].strip()=='Concrete risk.'

@pytest.mark.parametrize('verdict', [True, False])
def test_unconstrained_xml_reasoning_preserves_markup(verdict):
    reasoning = 'The observation contains "<MARKER>" with a claim.'
    header = '\n</parameter>\n<parameter=reasoning>\n'
    closing = '\n</parameter>\n</function>\n'
    assert parse_boolean_reasoning('qwen3.8', verdict, header + reasoning + closing,
                                   allow_markup=True) == reasoning
    for malformed in (header + reasoning, header + closing, header + reasoning + closing + closing):
        with pytest.raises(ValueError):
            parse_boolean_reasoning('qwen3.8', verdict, malformed, allow_markup=True)


def test_xml_reasoning_requires_text_and_bounds_leading_whitespace():
    for text in ('\n\n', (' '*20)+'Concrete risk.'):
        continuation='</arg_value><arg_key>reasoning</arg_key><arg_value>\n'+text+'</arg_value></tool_call>'
        with pytest.raises(ValueError):
            parse_boolean_reasoning('glm5.3',True,continuation)
    continuation='</arg_value><arg_key>reasoning</arg_key><arg_value>\nConcrete'+(' '*20)+'risk.</arg_value></tool_call>'
    assert parse_boolean_reasoning('glm5.3',True,continuation)=='Concrete'+(' '*20)+'risk.'


def test_probability_includes_split_boolean_prefixes_and_nucleus_filtering():
    probs=boolean_probabilities({1:math.log(.54),2:math.log(.09),3:math.log(.18),4:math.log(.09)},((1,2),(3,4)),top_p=.79)
    assert math.isclose(probs['yes_normalized'],.7)
    assert math.isclose(probs['yes_after_top_k_top_p'],.75)
    assert math.isclose(probs['other'],.1)


def test_forced_branch_preserves_prefix_and_only_decodes_after_verdict():
    class Tokenizer:
        def encode(self,text,add_special_tokens=False):
            return [ord(char) for char in text]
        def decode(self,tokens,skip_special_tokens=False):
            return ''.join(map(chr,tokens))
    tokenizer=Tokenizer()
    compiled=dict(model_family='qwen3.8',token_ids=[90,91,92],newline_token_ids=[])
    for verdict in (True,False):
        request=forced_boolean_request(compiled,1,'assistant',tokenizer,verdict)
        assert request['input_ids'][:2]==[90,91]
        word='true' if verdict else 'false'
        assert request['input_ids'][-len(word):]==tokenizer.encode(word)
        assert request['sampling_params']['temperature']==.2
        continuation='\n</parameter>\n<parameter=reasoning>\nConcrete risk.\n</parameter>\n</function>\n'
        assert re.fullmatch(request['sampling_params']['regex'],continuation)
        assert not re.fullmatch(request['sampling_params']['regex'],word+continuation)
        assert not re.fullmatch(request['sampling_params']['regex'],
            continuation.replace('</parameter>\n</function>','</parameter>'+'\r '*20+'</function>'))
