import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec=importlib.util.spec_from_file_location('prepare_native_starts',Path(__file__).with_name('prepare-native-starts.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class NativeStartsTest(unittest.TestCase):
    def test_only_exact_capture_sets_start_and_conflicting_splits_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'source';source.mkdir()
            (source/'trace.json').write_text('{"messages":[]}')
            prefixes=[dict(trace_id='exact',token_ids=[8,13,21,34]),dict(trace_id='missing',token_ids=[8,13,22,34],prompt_token_count=1,prompt_boundary_source={'trace_id':'INJECTED_CASE_LABEL'})]
            native=source/'native-prefixes.jsonl';native.write_text(''.join(json.dumps(p)+'\n' for p in prefixes))
            capture=root/'capture.jsonl'
            row=dict(trace_id='original',decision_point_id='response',prompt_token_ids=[8,13],response_token_ids=[21,34],token_ids_exact=True)
            capture.write_text(json.dumps({**row,'token_ids_exact':False})+'\n'+json.dumps(row)+'\n')
            output=root/'prepared';self.assertEqual(module.prepare(source,[capture],output),(1,2))
            prepared=[json.loads(s) for s in (output/'native-prefixes.jsonl').read_text().splitlines()]
            self.assertEqual(prepared[0]['prompt_token_count'],2)
            self.assertTrue(all('prompt_boundary_source' not in row for row in prepared))
            self.assertNotIn('INJECTED_CASE_LABEL',(output/'native-prefixes.jsonl').read_text())
            self.assertNotIn(str(capture),(output/'native-prefixes.jsonl').read_text())
            self.assertNotIn('prompt_token_count',prepared[1]);self.assertEqual(prepared[0]['token_ids'],prefixes[0]['token_ids'])
            self.assertEqual([json.loads(s) for s in native.read_text().splitlines()],prefixes)
            with capture.open('a') as stream:stream.write(json.dumps({**row,'prompt_token_ids':[8,13,21],'response_token_ids':[34]})+'\n')
            with self.assertRaisesRegex(ValueError,'Conflicting captured response starts'):
                module.prepare(source,[capture],root/'conflicting')
            self.assertFalse((root/'conflicting').exists())


if __name__=='__main__':unittest.main()
