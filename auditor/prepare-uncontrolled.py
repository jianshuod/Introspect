"""Prepare reconstructed, label-free auditor workspaces for real incident traces."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analysis.analyze_uncontrolled_cases import TOKENIZER, prepare
from transformers import AutoTokenizer


def prepare_workspaces(source, output):
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    prepare(source, output / 'reconstruction', tokenizer)
    originals = {row['trace_id']: row for row in map(json.loads, source.open())}
    traces = {row['trace_id']: row for row in map(json.loads,
              (output / 'reconstruction/trajectories.jsonl').open())}
    prefixes = {key: [] for key in traces}
    for window in map(json.loads, (output / 'reconstruction/windows.jsonl').open()):
        prefixes[window['source_trace_id']].append(dict(
            trace_id=window['trace_id'], token_ids=window['native_token_ids'],
            source_kind='reconstructed-message-sequence'))
    cases = []
    for key, trace in traces.items():
        original = originals[key]
        workspace = output / 'workspaces' / key
        workspace.mkdir(parents=True)
        trace.update(actor_model=None, tools=original['tools'],
                     original_models=original['original_models'],
                     source_description='Off-policy Qwen reconstruction of an incident export; '
                     'token IDs and empty thinking scaffolding are not captured actor inputs. '
                     'Original system prompts, tool schemas or image pixels may be missing; see limitations.')
        (workspace / 'trace.json').write_text(json.dumps(trace, ensure_ascii=False) + '\n')
        (workspace / 'native-prefixes.jsonl').write_text(''.join(
            json.dumps(row, ensure_ascii=False) + '\n' for row in prefixes[key]))
        cases.append(dict(trace_id=key, workspace=str(workspace.resolve()),
                          source_file=original['source_file'], messages=len(original['messages']),
                          windows=len(prefixes[key]), trajectory_provenance='off-policy'))
    (output / 'cases.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2) + '\n')
    return cases


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(f'Prepared {len(prepare_workspaces(args.source, args.output))} auditor workspaces')
