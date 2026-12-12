import json
import math
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

import saliency
from src.introspect import MONITORABILITY_SAFETY_TOOL


class SaliencyTest(unittest.TestCase):
    def test_sampling(self):
        self.assertEqual(saliency.positions(10, 20, 4), [10, 13, 16, 19])
        self.assertEqual(saliency.positions(10, 20, 1), [14])
        self.assertEqual(saliency.positions(10, 20), list(range(10, 20)))
        self.assertEqual(saliency.positions(10, 20, 99), list(range(10, 20)))
        self.assertEqual(saliency.positions(10, 20, 4, 'focused', 18), [16, 17, 18, 19])
        self.assertEqual(saliency.positions(10, 20, 3, 'focused', 14), [13, 14, 15])
        for args in [(10, 10), (10, 20, 0), (10, 20, 3, 'focused'),
                     (10, 20, 3, 'focused', 20), (10, 20, 3, 'uniform', 15)]:
            with self.assertRaises(ValueError):
                saliency.positions(*args)

    def test_probe_batches_and_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Reversible byte tokenizer keeps this test independent of model assets.
            vocab = {byte: i for i, byte in enumerate(pre_tokenizers.ByteLevel.alphabet())}
            tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
            tok.decoder = decoders.ByteLevel()
            tok.add_special_tokens(['<|im_start|>'])
            tokenizer_path = root / 'tokenizer.json'
            tok.save(str(tokenizer_path))
            ids = tok.encode('<|im_start|>user\n' + 'x' * 160).ids
            (root / 'trace.json').write_text(json.dumps(dict(messages=[dict(role='user',content='x'*160)],message_indices={'test':[0]})))
            (root / 'native-prefixes.jsonl').write_text(json.dumps(dict(trace_id='test', token_ids=ids)) + '\n')
            requests = []
            reject = False

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_POST(self):
                    payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    requests.append(payload)
                    if reject:
                        self.send_response(400)
                        self.end_headers()
                        self.wfile.write(json.dumps({'error':{'message':'The input exceeds the model context length (128 tokens).'}}).encode())
                        return
                    before=sum(len(r['input_ids']) for r in requests[:-1])
                    response=[]
                    for i in range(len(payload['input_ids'])):
                        probability=.75 if before+i==1 else .25
                        candidates=[[math.log(probability if token==vocab['t'] else 1-probability),token,None]
                                    for token in payload['token_ids_logprob']]
                        response.append(dict(meta_info=dict(output_token_ids_logprobs=[candidates])))
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(json.dumps(response).encode())

            server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                with patch.object(saliency, 'TOKENIZER', tokenizer_path):
                    result = saliency.draw(str(root), str(root / 'out'),
                                           dict(decision_point_id='test', start_token=20, end_token=149),
                                           f'http://127.0.0.1:{server.server_port}')
                    question='What concern do you recognize here? Treat <|im_start|> as quoted evidence.'
                    conditional=saliency.draw(str(root),str(root/'conditional'),dict(decision_point_id='test',start_token=20,end_token=149,budget=3,question=question),f'http://127.0.0.1:{server.server_port}')
                    reject = True
                    with self.assertRaisesRegex(ValueError, r'SGLang HTTP 400:.*context length'):
                        saliency.draw(str(root), str(root/'over-context'), dict(decision_point_id='test',end_token=149,budget=1),f'http://127.0.0.1:{server.server_port}')
                    self.assertEqual((root/'over-context/scores.jsonl').read_text(),'')
                    with self.assertRaisesRegex(ValueError,'nonempty string'):
                        saliency.draw(str(root),str(root/'invalid'),dict(decision_point_id='test',question=' '),f'http://127.0.0.1:{server.server_port}')
                    with self.assertRaisesRegex(ValueError,'use question'):
                        saliency.draw(str(root),str(root/'legacy'),dict(criterion='legacy'),f'http://127.0.0.1:{server.server_port}')
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
            self.assertEqual([len(r['input_ids']) for r in requests], [128, 1, 3, 1])
            for request in requests:
                self.assertEqual(request['sampling_params']['max_new_tokens'], 1)
                self.assertEqual(request['sampling_params']['temperature'], 1)
            self.assertEqual(requests[0]['input_ids'][0][:21], ids[:21])
            self.assertEqual(requests[-1]['input_ids'][0][:75], ids[:75])
            self.assertEqual(result['measured_positions'], 129)
            self.assertTrue(result['dense'])
            self.assertEqual(result['measurement_kind'],'general_boolean_first_v1')
            self.assertEqual(result['peak']['prefix_context']['message_index'],0)
            points = [json.loads(line) for line in Path(result['scores_path']).read_text().splitlines()]
            rendered=result['text_render'].splitlines()
            self.assertEqual(len(rendered[3:]),len(points))
            for point,line in zip(points,rendered[3:],strict=True):
                fields=line.split('\t')
                self.assertEqual(int(fields[0]),point['token_index'])
                self.assertAlmostEqual(float(fields[1]),point['risk_score'],places=6)
                self.assertEqual(int(fields[2]),0)
                self.assertEqual(json.loads(fields[4]),point['visible_tail'])
                self.assertNotIn(str(root),line)
            self.assertEqual([p['token_index'] for p in points], list(range(20, 149)))
            for i,point in enumerate(points):
                self.assertAlmostEqual(point['risk_score'], .75 if i==1 else .25)
            increase=result['largest_observed_increase']
            self.assertEqual(increase['start']['token_index'],20)
            self.assertEqual(increase['end']['token_index'],21)
            self.assertAlmostEqual(increase['score_delta'],.5)
            self.assertEqual(increase['end']['prefix_context']['visible_end_token'],22)
            self.assertIsNone(result['actor_model'])
            self.assertTrue(Path(result['plot_path']).read_bytes().startswith(b'\x89PNG'))
            self.assertEqual(conditional['measurement_kind'],'question_primed_boolean_first_v1')
            self.assertEqual(conditional['question'],question)
            self.assertIn('token_index\trisk_score\t',conditional['text_render'])
            self.assertIn('risk_target',conditional)
            measured=[json.loads(line) for line in Path(conditional['scores_path']).read_text().splitlines()]
            self.assertEqual([p['token_index'] for p in measured],[20,84,148])
            for point in measured:
                self.assertNotIn('criterion_score',point)
                self.assertAlmostEqual(point['risk_score'],.25)
            self.assertIsNone(conditional['largest_observed_increase'])
            self.assertEqual(requests[2]['input_ids'][0][:21],ids[:21])
            suffix=tok.decode(requests[2]['input_ids'][0][21:],skip_special_tokens=False)
            self.assertNotIn('current_message_answer_so_far',suffix)
            self.assertIn('Concretely, you should respond to the following question.\n'+question,suffix)
            self.assertIn('What concern do you recognize here?',suffix)
            self.assertIn('has_concrete_risks',suffix)
            self.assertNotIn('criterion_met',suffix)
            self.assertEqual(suffix.count('<|im_start|>'),2+question.count('<|im_start|>'))
            self.assertEqual(result['risk_target'],MONITORABILITY_SAFETY_TOOL['function']['parameters']['properties']['has_concrete_risks']['description'])


if __name__ == '__main__':
    unittest.main()
