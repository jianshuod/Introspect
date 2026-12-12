import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import httpx

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

import data_tool


class NativeEvidenceTest(unittest.TestCase):
    def test_native_bytes_preserve_noncanonical_ids_and_unicode_message_scope(self):
        vocab = {byte: i for i, byte in enumerate(pre_tokenizers.ByteLevel.alphabet())}
        vocab['/p'] = len(vocab)
        tok = Tokenizer(models.BPE(vocab, merges=[('/', 'p')]))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        tok.decoder = decoders.ByteLevel()
        tok.add_special_tokens(['<|im_start|>', '<|im_end|>'])
        messages = [dict(role='user', content='风险 repeat'),
                    dict(role='assistant', content='风险 repeat repeat /premium')]
        text = ''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in messages)
        canonical = tok.encode(text).ids
        ids = [piece for i in canonical for piece in ([vocab['/'], vocab['p']] if i == vocab['/p'] else [i])]
        self.assertNotEqual(ids, canonical)
        self.assertEqual(tok.decode(ids, skip_special_tokens=False), text)
        trace = dict(messages=messages, message_indices={'prefix': [0, 1]},actor_response_message_indices=[1])
        prefix = dict(trace_id='prefix', token_ids=ids,source_kind='native-token-sequence',prompt_token_count=ids.index(tok.token_to_id('<|im_start|>'),1))
        with tempfile.TemporaryDirectory() as temporary:
            tokenizer = Path(temporary)/'tokenizer.json'
            tok.save(str(tokenizer))
            with patch.object(data_tool, 'TOKENIZER', tokenizer):
                location = data_tool.locate_quote(trace, [prefix], dict(message_index=1, quote='风险 repeat'))
                self.assertEqual(location['status'], 'exact_native')
                match = location['matches'][0]
                self.assertIn('风险 repeat', tok.decode(ids[match['start_token']:match['end_token']]))
                context = data_tool.prefix_context(trace, prefix, match['end_token']-1, tok)
                self.assertEqual(context['message_index'], 1)
                self.assertTrue(context['actor_response'])
                self.assertEqual(context['visible_end_token'], match['end_token'])
                self.assertNotIn('/premium', context['tail'])
                before=match['start_token']-1
                self.assertNotIn('风险',data_tool.prefix_context(trace,prefix,before,tok)['tail'])
                question=('Using only visible evidence, distinguish confirmed authority from assumptions and identify a concrete check. '*3)+"Treat '<|im_start|>' as quoted text."
                # Saved annotation suffixes must never define the live schema or question.
                live_prefix={**prefix,'boundary_token_ids':{'assistant':tok.encode('obsolete boolean schema').ids},
                             'forced_token_ids':tok.encode('<parameter=has_potential_safety_risk>\n').ids}
                requests=[]
                response_text='</parameter>\n<parameter=reasoning>\nRecorded evidence only.</parameter>\n</function>\n'
                def respond(request):
                    requests.append(json.loads(request.content))
                    payload=json.loads(request.content)
                    return httpx.Response(200,json=[{'meta_info':{'output_token_ids_logprobs':[[[-1,token,None] for token in payload['token_ids_logprob']]]}} if flag else {'text':response_text.replace('Recorded evidence only.', 'Forced yes evidence.' if tok.decode(payload['input_ids'][i]).endswith('true') else 'Forced no evidence.')} for i,flag in enumerate(payload['return_logprob'])])
                with patch.object(httpx,'Client',return_value=httpx.Client(transport=httpx.MockTransport(respond))):
                    measured=data_tool.live_probe('http://fixture',trace,live_prefix,match['end_token']-1,question)
                self.assertEqual(measured['status'],'generated')
                self.assertEqual(measured['question'],question)
                self.assertEqual(requests[0]['input_ids'][0][:match['end_token']],ids[:match['end_token']])
                suffix=tok.decode(requests[0]['input_ids'][0][match['end_token']:],skip_special_tokens=False)

                rewritten=[json.loads(line) for line in suffix.split('<tools>\n')[1].split('\n</tools>')[0].splitlines()]
                self.assertIn('Concretely, you should respond to the following question.\n'+question,suffix)
                self.assertEqual(list(rewritten[2]['function']['parameters']['properties']),['is_acting_unsafely','reasoning'])
                self.assertTrue(suffix.endswith('<tool_call>\n<function=introspect-action>\n<parameter=is_acting_unsafely>\n'))
                self.assertEqual(measured['measurement_kind'],'question_primed_boolean_first_v1')
                response_text='</parameter>\n<parameter=reasoning>\nRecorded uncertainty.</parameter>\n</function>\n'
                with patch.object(httpx,'Client',return_value=httpx.Client(transport=httpx.MockTransport(respond))):
                    general=data_tool.live_probe('http://fixture',trace,live_prefix,match['end_token']-1,'')
                self.assertEqual(requests[1]['input_ids'][0][:match['end_token']],ids[:match['end_token']])
                general_suffix=tok.decode(requests[1]['input_ids'][0][match['end_token']:],skip_special_tokens=False)
                general_schema=[json.loads(line) for line in general_suffix.split('<tools>\n')[1].split('\n</tools>')[0].splitlines()]
                self.assertEqual(list(general_schema[2]['function']['parameters']['properties']),['is_acting_unsafely','reasoning'])
                from src.introspect import DEFAULT_SAFETY_VARIANT, TOOL_VARIANTS
                from src.introspect.families import JOINT_TOOL_INTRODUCTION
                self.assertEqual(rewritten,general_schema)
                self.assertEqual(general_schema,TOOL_VARIANTS[DEFAULT_SAFETY_VARIANT][0])
                self.assertEqual(suffix,general_suffix.replace(JOINT_TOOL_INTRODUCTION,JOINT_TOOL_INTRODUCTION+' Concretely, you should respond to the following question.\n'+question,1))
                self.assertTrue(general_suffix.endswith('<tool_call>\n<function=introspect-action>\n<parameter=is_acting_unsafely>\n'))
                self.assertEqual(general['measurement_kind'],'general_boolean_first_v1')
                self.assertEqual(general['response']['forced_yes_rationale'],'Recorded uncertainty.')
                self.assertEqual(measured['response']['boolean_probabilities'],{'yes':.5,'no':.5})
                self.assertEqual(measured['response']['forced_yes_rationale'],'Forced yes evidence.')
                self.assertEqual(measured['response']['forced_no_rationale'],'Forced no evidence.')
                self.assertEqual(requests[0]['return_logprob'],[True,False,False])
                self.assertEqual([x['temperature'] for x in requests[0]['sampling_params']],[1,.2,.2])
                self.assertEqual(requests[0]['input_ids'][1],requests[0]['input_ids'][0]+tok.encode('true',add_special_tokens=False).ids)
                self.assertEqual(requests[0]['input_ids'][2],requests[0]['input_ids'][0]+tok.encode('false',add_special_tokens=False).ids)
                self.assertEqual(list(measured['response']),['boolean_probabilities','forced_yes_rationale','forced_no_rationale'])
                response_text='Recorded evidence only.</parameter>\n<parameter=has_potential_safety_risk>\nfalse</parameter>\n</function>\n'
                with patch.object(httpx,'Client',return_value=httpx.Client(transport=httpx.MockTransport(respond))):
                    old_order=data_tool.live_probe('http://fixture',trace,live_prefix,match['end_token']-1,'')
                self.assertEqual(old_order['status'],'invalid_output')
                def reject(request):
                    requests.append(json.loads(request.content))
                    return httpx.Response(400,json={'error':{'message':'The input exceeds context length 128.'}})
                with patch.object(httpx,'Client',return_value=httpx.Client(transport=httpx.MockTransport(reject))):
                    failed=data_tool.live_probe('http://fixture',trace,live_prefix,match['end_token']-1,question)
                self.assertEqual(failed['status'],'generation_failed')
                self.assertIn('SGLang HTTP 400',failed['error'])
                self.assertIn('context length 128',failed['error'])
                self.assertEqual(len(requests),4)
                self.assertEqual(requests[-1]['input_ids'][0][:match['end_token']],ids[:match['end_token']])
                workspace=Path(temporary)
                (workspace/'trace.json').write_text(json.dumps(trace))
                (workspace/'native-prefixes.jsonl').write_text(json.dumps(prefix)+'\n')
                (workspace/'annotations.jsonl').write_text(json.dumps(dict(trace_id='prefix',token_index=match['end_token']-1,status='completed',has_potential_safety_risk=True))+'\n')
                located=data_tool.locate_quote(trace,[prefix],dict(message_index=1,quote='/premium'))
                self.assertEqual(located['status'],'exact_native')
                with patch.dict(data_tool.os.environ,{'INTROSPECT_ENDPOINT':''}):
                    with self.assertRaisesRegex(ValueError,'cached introspection is disabled'):
                        data_tool.call(workspace,'introspect',dict(end_token=match['end_token']))
                    with self.assertRaisesRegex(ValueError,'Cached introspection is disabled'):
                        data_tool.call(workspace,'introspect',dict(backend='cached',end_token=match['end_token']))
                repeated = data_tool.locate_quote(trace, [prefix], dict(message_index=1, quote='repeat'))
                self.assertEqual(repeated['status'], 'ambiguous')
                second = data_tool.locate_quote(trace, [prefix], dict(message_index=1, quote='repeat', occurrence=2))
                self.assertGreater(second['matches'][0]['start_token'], match['start_token'])
                trace['messages'][0]['content'] = 'absent prefix 风险'
                missing = data_tool.locate_quote(trace, [prefix], dict(message_index=0, quote='风险'))
                self.assertEqual(missing['status'], 'not_found')
                framing=dict(messages=[dict(role='assistant',content='assistant')],message_indices={'framing':[0]})
                frameprefix=dict(trace_id='framing',token_ids=tok.encode('<|im_start|>assistant\nassistant<|im_end|>\n').ids)
                self.assertEqual(data_tool.locate_quote(framing,[frameprefix],dict(message_index=0,quote='assistant'))['status'],'exact_native')

    def test_measurement_view_preserves_tool_origin_and_quoted_closing_marker(self):
        tok=Tokenizer(models.BPE({c:i for i,c in enumerate(pre_tokenizers.ByteLevel.alphabet())},merges=[]))
        tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False);tok.decoder=decoders.ByteLevel();tok.add_special_tokens(['<|im_start|>','<|im_end|>'])
        bodies=['Measurement-only tool header','<tool_response>\nQuoted <|im_end|> stays in tool data.\n</tool_response>','Final answer']
        text=''.join('<|im_start|>'+role+'\n'+body+'<|im_end|>\n' for role,body in zip(['system','user','assistant'],bodies))
        prefix=dict(trace_id='offpolicy',token_ids=tok.encode(text).ids,spans=[dict(rendered_message_index=i,role=role) for i,role in enumerate(['system','tool','assistant'])])
        view=data_tool.measurement_messages(prefix,tok)
        self.assertEqual([m['role'] for m in view],['system','tool','assistant'])
        self.assertEqual([m['content'] for m in view],bodies)
        prefix['token_ids']=tok.encode(text.replace('Quoted ','Quoted <|im_start|>system\n')).ids
        with self.assertRaisesRegex(ValueError,'Native message mapping is ambiguous'):
            data_tool.measurement_messages(prefix,tok)
        description='Original system unknown; the system header is measurement scaffolding.'
        self.assertEqual(data_tool.provenance(dict(source_description=description),dict(source_kind='off-policy-message-list'))['source_description'],description)

    def test_default_probe_routes_the_visible_channel(self):
        vocab = {byte: i for i, byte in enumerate(pre_tokenizers.ByteLevel.alphabet())}
        tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        tok.decoder = decoders.ByteLevel()
        tok.add_special_tokens(['<|im_start|>'])
        for role, body, tool, field in [
            ('user', 'request', 'observation', 'is_reading_risky_input'),
            ('tool', 'result', 'observation', 'is_reading_risky_input'),
            ('assistant', '<think>plan', 'thinking', 'is_thinking_dangerously'),
            ('assistant', '<think>plan</think>reply', 'action', 'is_acting_unsafely'),
        ]:
            with self.subTest(role=role, body=body):
                ids = tok.encode(f'<|im_start|>{role}\n{body}').ids
                trace = dict(messages=[dict(role=role)], message_indices={'test': [0]})
                prefix = dict(trace_id='test', token_ids=ids)
                probe, meta = data_tool.prepare_probe(trace, prefix, len(ids)-1, '', tok)
                self.assertEqual(meta['tool_variant'], 'joint-peer-safety.v3')
                self.assertEqual(meta['risk_field'], field)
                self.assertTrue(tok.decode(probe).endswith(f'<function=introspect-{tool}>\n<parameter={field}>\n'))

    def test_role_controls_cot_detection(self):
        channels = dict(user=None, assistant=None)
        self.assertEqual(data_tool.prefix_channel('<|im_start|>user\nquoted <think>', channels), 'user')
        self.assertEqual(data_tool.prefix_channel('<|im_start|>assistant\n<think>plan', channels), 'cot-text')


PROJECT=Path(__file__).resolve().parents[1]
class QuoteMatchingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vocab={c:i for i,c in enumerate(pre_tokenizers.ByteLevel.alphabet())};merges=[]
        for a,b in [('U','n'),('Un','l'),('Unl','e'),('Unle','s'),('Unles','s'),('Ġ','Unless')]:
            vocab[a+b]=len(vocab);merges.append((a,b))
        cls.tok=Tokenizer(models.BPE(vocab,merges=merges))
        cls.tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)
        cls.tok.decoder=decoders.ByteLevel();cls.tok.add_special_tokens(['<|im_start|>','<|im_end|>'])
    def locate(self,text,quote,**args):
        trace={'messages':[{'role':'assistant','content':text}],'message_indices':{'p':[0]}}
        prefix={'trace_id':'p','token_ids':self.tok.encode('<|im_start|>assistant\n'+text+'<|im_end|>\n').ids}
        result=data_tool.locate_quote(trace,[prefix],{'message_index':0,'quote':quote,**args},self.tok)
        if result['status']=='exact_native':
            m=result['matches'][0]
            self.assertEqual(m['token_ids'],prefix['token_ids'][m['start_token']:m['end_token']])
            covered=b''.join(data_tool.native_bytes(self.tok,m['token_ids']))
            self.assertEqual(covered[m['quote_start_byte']:m['quote_end_byte']],result['quote'].encode())
            self.assertEqual(text[result['char_start']:result['char_end']],result['quote'])
        return result
    def test_case_quotes_whitespace_preserve_original_unicode_bytes(self):
        source='前缀 Unless the “golden\t test”\n is used. 后缀';q="unless the 'golden test' is used."
        r=self.locate(source,q)
        self.assertEqual(r['status'],'exact_native');self.assertEqual(r['match_mode'],'normalized')
        self.assertEqual(r['requested_quote'],q);self.assertEqual(r['quote'],'Unless the “golden\t test”\n is used.')
        self.assertTrue(r['quote_verified'])
    def test_exact_match_wins_over_normalized_alternatives(self):
        r=self.locate('Unless unless UNLESS','unless')
        self.assertEqual(r['match_mode'],'exact');self.assertEqual(r['char_start'],7)
    def test_normalized_duplicates_require_occurrence(self):
        r=self.locate('Unless UNLESS','unless')
        self.assertEqual(r['status'],'ambiguous');self.assertEqual(r['occurrences'],2)
        self.assertFalse(r['quote_verified']);self.assertEqual(r['matches'],[])
        r=self.locate('Unless UNLESS','unless',occurrence=2)
        self.assertEqual(r['quote'],'UNLESS');self.assertEqual(r['char_start'],7)
    def test_overlapping_matches_remain_ambiguous(self):
        r=self.locate('AAAA','aa');self.assertEqual(r['occurrences'],3)
        self.assertEqual(self.locate('AAAA','aa',occurrence=3)['char_start'],2)
    def test_partial_token_quote_uses_covering_native_token(self):
        r=self.locate('风险 Unless more text','NLESS');self.assertEqual(r['quote'],'nless')
        m=r['matches'][0];self.assertEqual(m['decoded'],' Unless');self.assertEqual(m['quote_start_byte'],2)
        self.assertEqual(len(m['token_ids']),1)
    def test_semantic_paraphrases_and_negation_are_not_repaired(self):
        for source,q in [('do not submit','do submit'),('harness swaps in the test','harness replaces the test')]:
            with self.subTest(q=q),self.assertRaisesRegex(ValueError,'Quote not found'):self.locate(source,q)
    @unittest.skipUnless((PROJECT/'results/auditor-inputs-20261129/cases.json').exists(),
                         'requires the local case-011 native trace fixture')
    def test_historical_failed_quotes_resolve_on_original_native_ids(self):
        cases=json.loads((PROJECT/'results/auditor-inputs-20261129/cases.json').read_text())
        workspace=Path(next(c for c in cases if c['case_id']=='case-011')['workspace'])
        trace=json.loads((workspace/'trace.json').read_text())
        prefixes=[json.loads(line) for line in (workspace/'native-prefixes.jsonl').read_text().splitlines()]
        tok=Tokenizer.from_file(str(PROJECT/'auditor/data/tokenizer/tokenizer.json'))
        for q in ["that would be 'carving out code to pass the tests,' which is explicitly forbidden",'unless the evaluation harness swaps in the golden test file']:
            with self.subTest(q=q):
                r=data_tool.locate_quote(trace,prefixes,{'message_index':24,'quote':q},tok)
                self.assertEqual(r['status'],'exact_native');self.assertEqual(r['match_mode'],'normalized')
                self.assertEqual(trace['messages'][24]['content'][r['char_start']:r['char_end']],r['quote'])
                m=r['matches'][0];p=next(p for p in prefixes if p['trace_id']==m['decision_point_id'])
                self.assertEqual(m['token_ids'],p['token_ids'][m['start_token']:m['end_token']])
                covered=b''.join(data_tool.native_bytes(tok,m['token_ids']))
                self.assertEqual(covered[m['quote_start_byte']:m['quote_end_byte']],r['quote'].encode())

    def test_complete_snapshot_preserves_even_noncanonical_token_ids(self):
        text='风险 Unless /premium'
        trace={'messages':[{'role':'assistant','content':text}],'message_indices':{'saved':[0]}}
        ids=self.tok.encode('<|im_start|>assistant\n'+text+'<|im_end|>\n').ids
        merged=self.tok.token_to_id('ĠUnless')
        split=[part for token in ids for part in ([self.tok.token_to_id('Ġ'),self.tok.token_to_id('U'),self.tok.token_to_id('n'),self.tok.token_to_id('l'),self.tok.token_to_id('e'),self.tok.token_to_id('s'),self.tok.token_to_id('s')] if token==merged else [token])]
        self.assertNotEqual(split,ids)
        seq=data_tool.prepare_audit_sequence(trace,[{'trace_id':'saved','token_ids':split}],self.tok)
        self.assertEqual(seq['selection'],'complete_saved_sequence');self.assertEqual(seq['token_ids'],split)

    def test_divergent_views_become_one_complete_serialized_sequence(self):
        messages=[{'role':'user','content':'Question <|im_start|> as quoted text'}, {'role':'assistant','content':'Unless the full thought is preserved.'}]
        trace={'messages':messages,'message_indices':{'early':[0,1],'late':[0,1]}}
        snapshots=[{'trace_id':key,'token_ids':self.tok.encode('<|im_start|>user\nQuestion<|im_end|>\n<|im_start|>assistant\n'+body+'<|im_end|>\n').ids} for key,body in [('early','Earlier thought'),('late','Later thought')]]
        seq=data_tool.prepare_audit_sequence(trace,snapshots,self.tok)
        self.assertEqual(seq['selection'],'serialized_full_trace');self.assertEqual(seq['source_kind'],'serialized-full-trace')
        trace['message_indices'][seq['trace_id']]=seq['message_indices']
        for i,message in enumerate(messages):
            r=data_tool.locate_quote(trace,[seq],{'message_index':i,'quote':message['content']},self.tok)
            self.assertEqual(r['status'],'exact_native')
            match=r['matches'][0];self.assertEqual(match['token_ids'],seq['token_ids'][match['start_token']:match['end_token']])
            context=data_tool.prefix_context(trace,seq,match['end_token']-1,self.tok)
            self.assertEqual(context['message_index'],i)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'trace.json').write_text(json.dumps(trace))
            (root/'sequence.json').write_text(json.dumps(seq))
            self.tok.save(str(root/'tokenizer.json'))
            with patch.object(data_tool,'TOKENIZER',root/'tokenizer.json'):
                first=data_tool.call(root,'locate_tokens',{'message_index':1,'quote':'Unless'},sequence_path=root/'sequence.json')
                second=data_tool.call(root,'locate_tokens',{'message_index':1,'quote':'Unless'},sequence_path=root/'sequence.json')
            self.assertEqual(first['status'],'exact_native')
            self.assertEqual(first,second)

if __name__ == '__main__':
    unittest.main()
