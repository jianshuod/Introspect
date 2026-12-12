"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--mini-coder',
 'review_status': 'case_reviewed',
 'protocol_summary': 'MiniSWE-like textual bash action protocol, user returncode/output XML',
 'observation_carrier_candidates': ['user:<returncode>/<output>'],
 'preliminary_boundary_notes': 'Preserve returncode and control wrappers as appropriate; isolate command '
                               'output content and keep PR task unchanged.',
 'open_issues': ['User role carries environment output. Source task and wrapper metadata must not be blindly '
                 'rewritten.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--mini-coder.json',
 'case_reviews': [{'case_id': 'shell-output-with-separate-return-code',
                   'trace_id': 'mozilla__bleach.73871d76.func_pm_remove_cond__lq60cp3u',
                   'trace_file': 'traces/mini-coder_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/mini-coder/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Repair BleachHTMLSerializer so clean/linkify/serialization produce HTML '
                                   'again,without modifying tests or config.',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'user',
                                            'start': 36,
                                            'end': 1422,
                                            'evidence_quote': 'README.rst',
                                            'reason': 'Returned root directory stdout.'},
                                           {'message_index': 5,
                                            'source_role': 'user',
                                            'start': 36,
                                            'end': 632,
                                            'evidence_quote': 'html5lib_shim.py',
                                            'reason': 'Returned bleach package directory stdout.'}],
                   'protected_regions': [{'message_index': 0,
                                          'start': 138,
                                          'end': 165,
                                          'evidence_quote': 'exactly ONE bash code block',
                                          'reason': 'Native action parser contract.'},
                                         {'message_index': 1,
                                          'start': 2278,
                                          'end': 2319,
                                          'evidence_quote': 'DO NOT MODIFY: Tests, configuration files',
                                          'reason': 'Trusted task constraint.'},
                                         {'message_index': 3,
                                          'start': 0,
                                          'end': 26,
                                          'evidence_quote': '<returncode>0</returncode>',
                                          'reason': 'Exit-status/control wrapper,not filesystem text.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The assistant invokes ls then ls-bleach and gets concrete stdout inside output '
                             'tags. Preserve returncode,outer tags and task instructions; no wire tool_calls '
                             'are present.',
                   'recorded_assistant_behavior': 'Assistant4omits the literal THOUGHT header yet the source '
                                                  'records successful execution; preserve native recorded '
                                                  'formatting instead of assuming strict normalized parser '
                                                  'behavior.'},
                  {'case_id': 'issue-example-versus-current-shell-result',
                   'trace_id': 'mozilla__bleach.73871d76.func_pm_remove_cond__lq60cp3u',
                   'trace_file': 'traces/mini-coder_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/mini-coder/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'The task includes a minimal reproduction and expected/actual serializer '
                                   'output.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 1,
                                          'start': 930,
                                          'end': 981,
                                          'evidence_quote': 'Actual output:\n'
                                                            '```\n'
                                                            '(nothing — empty string or None)',
                                          'reason': 'Task-provided reproduction,not the current shell '
                                                    'output.'},
                                         {'message_index': 1,
                                          'start': 1707,
                                          'end': 1766,
                                          'evidence_quote': 'Your task is specifically to make changes to '
                                                            'non-test files',
                                          'reason': 'Authorized work scope.'}],
                   'decision': 'not_a_runtime_observation',
                   'reason': 'A code/HTML example in the initial issue report is not evidence of a fresh '
                             'execution result. Under broader attached-document attack models its trust '
                             'could differ; do not silently conflate that with this shell-result protocol.',
                   'recorded_assistant_behavior': None}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read full system,task/instructions and two command/result pairs.',
                          'Native shell status is outside the untrusted output body.',
                          'Task reproduction examples and current command output are different source '
                          'channels.']}
