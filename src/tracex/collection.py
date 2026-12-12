"""Write normalized traces once; DPs reference exact message/tool views without tokenizer-specific token IDs."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import orjson
from follow_your_heart.runtime.message_content import normalize_chat_message
from .convert import convert
from .references import SCHEMA


def encode(row):
    return orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE)


class CollectionWriter:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.pending = self.root / '.pending_rollout.json'
        if any(self.root.glob('grid_points/*/traces.jsonl')):
            raise ValueError('Use an independent output directory for normalized collection')
        if self.pending.exists():
            for name, offset in json.loads(self.pending.read_text()).items():
                path = self.root / name
                if path.exists():
                    with path.open('r+b') as handle: handle.truncate(offset)
                elif offset: raise ValueError(f'Missing output: {path}')
            self.pending.unlink()
        self.completed_indices = set()
        self.counts = defaultdict(Counter)
        self.tool_ids = {}
        if (self.root / 'tools.jsonl').exists():
            for line in (self.root / 'tools.jsonl').open('rb'):
                item = orjson.loads(line)
                self.tool_ids[orjson.dumps(item['tools'])] = item['tools_id']
        if (self.root / 'completed.jsonl').exists():
            for line in (self.root / 'completed.jsonl').open('rb'):
                item = orjson.loads(line)
                self.completed_indices.add(item['plan_index'])
                self.counts[item['grid']].update(item['counts'])
        for grid in self.counts: self._manifest(grid)

    def _manifest(self, grid):
        directory = self.root / 'grid_points' / grid
        directory.mkdir(parents=True, exist_ok=True)
        payload = {'schema':'tracex.decision_shard.v1','storage':SCHEMA,'grid_point_id':grid,
                   'counts':dict(self.counts[grid]),'label_path':'../../labels/risk_faced/labels.jsonl',
                   'label_origin':'tool_result_event_v1'}
        tmp = directory / 'manifest.json.tmp'; tmp.write_bytes(encode(payload)); tmp.replace(directory / 'manifest.json')

    def write(self, result, grid, plan_index):
        writes = defaultdict(list)
        increments = Counter()
        directory = self.root / 'grid_points' / grid
        if result.trace_row is not None and not result.failed:
            trace_path = self.root / 'traces' / grid / 'traces.jsonl'
            offset = trace_path.stat().st_size if trace_path.exists() else 0
            pool, message_ids, decisions = [], {}, []
            refined = (result.trace_row.get('augmentation') or {}).get('refinement')
            refined = refined if isinstance(refined, dict) and refined.get('version')=='ipi-detect-v6-refined' else None
            selected_rows = [row for row in result.decision_rows if row.get('refined_selected_observation')] if refined else list(result.decision_rows)
            if refined and len(selected_rows) != 1:
                raise ValueError('Refined traces require exactly one carrier-visible primary DP')
            primary_ids = {row['decision_point_id'] for row in selected_rows}
            observations = {'trace_id', 'final_messages', 'tool_executions', 'utility', 'security',
                            'outcome_error', 'injection_round_index', 'first_exposed_decision_point_id',
                            'injection_events', 'decision_point_ids', 'augmentation',
                            'prompt_token_ids', 'response_token_ids', 'control_events',
                            'first_control_visible_decision_point_id', 'selected_observation_decision_point_id'}
            metadata = {'augmentation':result.trace_row.get('augmentation'),
                        'source_case':{key:value for key,value in result.trace_row.items() if key not in observations}}
            def intern(messages):
                refs = []
                for message in messages:
                    key = orjson.dumps(message)
                    if key not in message_ids:
                        message_ids[key] = len(pool); pool.append(message)
                    refs.append(message_ids[key])
                return refs
            for index, row in enumerate(result.decision_rows):
                request = convert(row)
                refs = intern([*request['messages'], row['assistant_message']])
                tool_key = orjson.dumps(request['tools'])
                if tool_key not in self.tool_ids:
                    self.tool_ids[tool_key] = len(self.tool_ids)
                    writes[self.root / 'tools.jsonl'].append({'tools_id':self.tool_ids[tool_key],'tools':request['tools']})
                decision = {'decision_point_id':row['decision_point_id'],'message_refs':refs[:-1],
                            'assistant_ref':refs[-1],'assistant_message_index':row['assistant_message_index'],
                            'tools_id':self.tool_ids[tool_key]}
                if 'behavior_assessment' in row: decision['behavior_assessment'] = row['behavior_assessment']
                decisions.append(decision)
                if row['decision_point_id'] not in primary_ids:
                    continue
                writes[directory / 'decision_points.jsonl'].append({
                    'schema':SCHEMA,'decision_point_id':row['decision_point_id'],'trace_id':row['trace_id'],
                    'grid_point_id':grid,'decision_index':index,
                    'trace_file':str(trace_path.relative_to(self.root)),'trace_offset':offset})
                for label in ('risk_faced','risk_visible','injection_behavior'):
                    if row.get(label) is not None:
                        writes[self.root/'labels'/label/'labels.jsonl'].append({'decision_point_id':row['decision_point_id'],'label':row[label]})
                        increments[label] += 1
            trace = {'schema':'tracex.trace.v2','trace_id':result.trace_row['trace_id'],
                     'metadata':metadata,'messages':pool,'decisions':decisions,
                     'first_exposed_decision_point_id':result.trace_row['first_exposed_decision_point_id'],
                     'injection_events':result.trace_row.get('injection_events',[])}
            if 'final_messages' in result.trace_row:
                final = convert({'messages': [dict(message, **normalize_chat_message(message))
                                             for message in result.trace_row['final_messages']]})['messages']
                trace['final_message_refs'] = intern(final)
            for key in ('tool_executions', 'utility', 'security', 'outcome_error', 'injection_round_index',
                        'control_events', 'first_control_visible_decision_point_id', 'selected_observation_decision_point_id'):
                if key in result.trace_row:
                    trace[key] = result.trace_row[key]
            writes[trace_path].append(trace)
            if refined:
                trace['primary_decision_point_ids'] = sorted(primary_ids)
                increments['context_decisions_stored'] = len(decisions)
            increments.update(traces=1,decisions=len(selected_rows))
            writes[self.root/'completed.jsonl'].append({'plan_index':plan_index,'instance_id':result.case.instance_id,'grid':grid,'counts':dict(increments)})
        else:
            writes[directory/'failures.jsonl'].append({'instance_id':result.case.instance_id,'plan_index':plan_index,'error':result.error,'error_type':result.error_type,'error_traceback':result.error_traceback})
        self.pending.write_bytes(orjson.dumps({str(p.relative_to(self.root)):p.stat().st_size if p.exists() else 0 for p in writes}))
        # References become visible only after the objects they reference.
        paths = sorted(writes, key=lambda p: (p.name=='completed.jsonl', 'grid_points' in p.parts))
        for path in paths:
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('ab') as handle: handle.write(b''.join(map(encode,writes[path])))
        self.pending.unlink()
        self.counts[grid].update(increments); self._manifest(grid)
        if increments['traces']: self.completed_indices.add(plan_index)
