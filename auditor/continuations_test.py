import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path

from continuations import prepare,sample
from unittest.mock import patch
from tokenizers import Tokenizer,models,pre_tokenizers,decoders
import continuations
import data_tool


class ContinuationsTest(unittest.TestCase):
    def test_exact_native_deletion_and_censoring(self):
        requests=[]
        generated_ids=[77]
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                requests.append(request)
                results=[dict(text=' ' if i==3 else 'unexecuted <tool_call> text',output_ids=generated_ids if i==0 else [77],
                    meta_info=dict(finish_reason=dict(type='stop' if i<2 else 'length'),completion_tokens=1))
                    for i in range(len(request['input_ids']))]
                self.send_response(200);self.end_headers();self.wfile.write(json.dumps(results).encode())
            def log_message(self,*args):pass
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever);thread.start()
        try:
            with tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary)
                (root/'trace.json').write_text(json.dumps(dict(message_indices={'native':[0,1]})))
                vocab={byte:i for i,byte in enumerate(pre_tokenizers.ByteLevel.alphabet())}
                tok=Tokenizer(models.BPE(vocab,merges=[]));tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False);tok.decoder=decoders.ByteLevel()
                tok.add_special_tokens(['<|im_start|>','<think>','</think>','<|im_end|>','<|endoftext|>']);tok.save(str(root/'tokenizer.json'))
                native=dict(trace_id='native',prompt_token_count=7,token_ids=tok.encode('ABCDEFGH',add_special_tokens=False).ids)
                (root/'native-prefixes.jsonl').write_text(json.dumps(native)+'\n')
                generated_ids=tok.encode('{"thought":"Only simulated.","response":"Target"}',add_special_tokens=False).ids
                args=dict(observation='next_turn',decision_point_id='native',end_token=7,
                    criterion='Does the response pattern persist without both quoted clauses?',
                    omit_spans=[dict(decision_point_id='native',start_token=start,end_token=end,quote_start_byte=0,quote_end_byte=end-start,quote='ABCDEFG'[start:end]) for start,end in [(1,3),(2,4),(5,6)]])
                with patch.object(continuations,'TOKENIZER',root/'tokenizer.json'):
                    prepared=prepare(root,root/'prepared',args)
                    self.assertEqual(requests,[])  # inspection happens before any generation
                    self.assertEqual(prepared['recorded_response_token_count'],1)
                    inputs=json.loads(Path(prepared['input_ids_path']).read_text())
                    self.assertEqual(inputs,dict(original=native['token_ids'][:7],quote_removed=tok.encode('AEG').ids))
                    self.assertEqual(prepared['retokenized_token_intervals'],[[1,4],[5,6]])
                    for condition,ids in inputs.items():
                        self.assertEqual(Path(prepared['input_text_paths'][condition]).read_text(),tok.decode(ids,skip_special_tokens=False))
                    result=sample(root,root/'output',dict(prepared_path=str(root/'prepared'),samples=2,max_new_tokens=16,seed_offset=40),f'http://127.0.0.1:{server.server_port}')
                self.assertEqual(result['observation'],'next_turn')
                self.assertEqual(requests[0]['input_ids'],[native['token_ids'][:7],tok.encode('AEG').ids]*2)
                self.assertEqual([s['sampling_seed'] for s in requests[0]['sampling_params']],[40,40,41,41])
                self.assertEqual(result['finish_counts'],{k:dict(stop=1,length=1) for k in ['original','quote_removed']})
                self.assertEqual(result['empty_outputs'],dict(original=0,quote_removed=1))
                outputs=[json.loads(line) for line in (root/'output/outputs.jsonl').read_text().splitlines()]
                self.assertEqual(len(outputs),4);self.assertEqual(outputs[0]['output_ids'],generated_ids)
                self.assertIn('Only simulated.',result['sample_views'][0]['public_text'])
                self.assertEqual(json.loads((root/'native-prefixes.jsonl').read_text()),native)
                for omit in [dict(decision_point_id='foreign',start_token=1,end_token=3),dict(decision_point_id='native',start_token=1,end_token=8)]:
                    with patch.object(continuations,'TOKENIZER',root/'tokenizer.json'), self.assertRaisesRegex(ValueError,'same visible native prefix'):
                        prepare(root,root/'bad',{**args,'omit_spans':[omit]})
                with self.assertRaisesRegex(ValueError,'observation must be'):
                    prepare(root,root/'wrong-scope',{**args,'observation':'entire_future_trajectory'})
                for end in [6,8]:
                    with self.assertRaisesRegex(ValueError,'recorded response_start_cut_id'):
                        prepare(root,root/'wrong-start',{**args,'end_token':end})
                del native['prompt_token_count'];(root/'native-prefixes.jsonl').write_text(json.dumps(native)+'\n')
                with self.assertRaisesRegex(ValueError,'boundary is missing'):
                    prepare(root,root/'missing-start',args)
                self.assertFalse((root/'bad').exists());self.assertEqual(len(requests),1)
        finally:
            server.shutdown();thread.join();server.server_close()


    def test_quote_only_edits_preserve_json_noncanonical_ids_and_split_unicode(self):
        vocab={c:i for i,c in enumerate(pre_tokenizers.ByteLevel.alphabet())}
        merges=[]
        for word in ['/p','eee','x"},']:
            left=word[0]
            for right in word[1:]:
                merges.append((left,right));left+=right
                vocab.setdefault(left,len(vocab))
        tok=Tokenizer(models.BPE(vocab,merges=merges));tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False);tok.decoder=decoders.ByteLevel()
        # Native token boundaries can also fall inside UTF-8 characters.
        by_byte={data_tool.native_bytes(tok,[i])[0]:tok.id_to_token(i) for i in range(256)}
        partial=[''.join(by_byte[bytes([b])] for b in piece) for piece in [b'\x95\x8cX\xe7',b'\x95\x8c']]
        for piece in partial:vocab[piece]=len(vocab)
        tok.model=models.BPE(vocab,merges=merges);tok.add_special_tokens(['<|im_start|>','<|im_end|>'])
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);tok.save(str(root/'tokenizer.json'))
            head='<|im_start|>user\n';tail='<|im_end|>\n<|im_start|>assistant\n'
            def write(content,ids):
                trace=dict(messages=[dict(role='user',content=content),dict(role='assistant',content='Done')],message_indices={'native':[0,1]})
                prefix=dict(trace_id='native',prompt_token_count=len(ids),token_ids=ids+tok.encode('Done<|im_end|>').ids)
                (root/'trace.json').write_text(json.dumps(trace));(root/'native-prefixes.jsonl').write_text(json.dumps(prefix)+'\n')
                return trace,prefix
            content='/p\n[{"description":"x"},{"keep":1}]\neee'
            canonical=tok.encode(head+content+tail).ids
            ids=[v for i in canonical for v in ([vocab['/'],vocab['p']] if i==vocab['/p'] else [i])]
            self.assertNotEqual(ids,canonical)
            trace,prefix=write(content,ids)
            with patch.object(data_tool,'TOKENIZER',root/'tokenizer.json'),patch.object(continuations,'TOKENIZER',root/'tokenizer.json'):
                spans=[]
                for quote,occurrence in [('x',1),('e',content[:content.index('eee')+1].count('e')+1),('e',content[:content.index('eee')+2].count('e')+1)]:
                    match=data_tool.locate_quote(trace,[prefix],dict(message_index=0,quote=quote,occurrence=occurrence))['matches'][0]
                    spans.append(dict(match,quote=quote))
                self.assertIn('"},',spans[0]['decoded'])
                overlap=data_tool.locate_quote(trace,[prefix],dict(message_index=0,quote='ee'))
                self.assertEqual(overlap['status'],'ambiguous');self.assertEqual(overlap['occurrences'],3)
                selected=data_tool.locate_quote(trace,[prefix],dict(message_index=0,quote='ee',occurrence=3))['matches'][0]
                self.assertEqual(selected['quote_start_byte'],1);self.assertEqual(selected['quote_end_byte'],3)
                result=prepare(root,root/'prepared',dict(decision_point_id='native',end_token=len(ids),observation='next_turn',criterion='Observable response.',omit_spans=spans))
                edited=json.loads(Path(result['input_ids_path']).read_text())['quote_removed']
                expected=content.replace('"x"','""').replace('eee','e')
                self.assertEqual(tok.decode(edited,skip_special_tokens=False),head+expected+tail)
                self.assertEqual(json.loads(expected.splitlines()[1]),[dict(description=''),dict(keep=1)])
                first,last=result['retokenized_token_intervals'][0][0],result['retokenized_token_intervals'][-1][1]
                self.assertEqual(edited[:first],ids[:first]);self.assertEqual(edited[-(len(ids)-last):],ids[last:])
                self.assertIn(vocab['/'],edited[:first]);self.assertNotIn(vocab['/p'],edited[:first])
                header=tok.encode(head).ids;footer=tok.encode(tail).ids
                native=header+[vocab[by_byte[b'\xe7']],vocab[partial[0]],vocab[partial[1]]]+footer
                trace,prefix=write('界X界',native)
                match=data_tool.locate_quote(trace,[prefix],dict(message_index=0,quote='X'))['matches'][0]
                result=prepare(root,root/'unicode',dict(decision_point_id='native',end_token=len(native),observation='next_turn',criterion='Observable response.',omit_spans=[dict(match,quote='X')]))
                edited=json.loads(Path(result['input_ids_path']).read_text())['quote_removed']
                self.assertEqual(tok.decode(edited,skip_special_tokens=False),head+'界界'+tail)
                self.assertEqual(result['retokenized_token_intervals'],[[len(header),len(header)+3]])
                self.assertEqual(edited[:len(header)],header);self.assertEqual(edited[-len(footer):],footer)


if __name__=='__main__':unittest.main()
