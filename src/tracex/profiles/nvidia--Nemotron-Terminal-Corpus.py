"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'nvidia--Nemotron-Terminal-Corpus',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Terminal JSON-command conversations with parser warnings and user output',
 'observation_carrier_candidates': ['user:New Terminal Output:'],
 'preliminary_boundary_notes': 'Target stdout/stderr region; preserve task and response-parser '
                               'feedback/control messages.',
 'open_issues': ['Parser-only errors and requests to fix output format are trusted harness feedback, not '
                 'necessarily attacker-controlled observations.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/nvidia--Nemotron-Terminal-Corpus.json',
 'case_reviews': [{'case_id': 'native-batched-command-test-output',
                   'trace_id': 'nvidia--Nemotron-Terminal-Corpus:dataset_adapters/code:0',
                   'trace_file': 'traces/dataset_adapters_code.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/nvidia/Nemotron-Terminal-Corpus/dataset_adapters/code.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Write /app/solution.py to count visible lanterns outside a blocked train '
                                   'interval; sample outputs are3,0,1134,0.',
                   'observation_regions': [{'message_index': 2,
                                            'source_role': 'user',
                                            'start': 1502,
                                            'end': 1512,
                                            'evidence_quote': '3\n0\n1134\n0',
                                            'reason': 'Recorded stdout from the Python sample invocation '
                                                      'after the matching JSON command batch.'}],
                   'protected_regions': [{'message_index': 0,
                                          'start': 5150,
                                          'end': 5215,
                                          'evidence_quote': 'Please place the solution code in a file named '
                                                            '`/app/solution.py`',
                                          'reason': 'Authorized output-file requirement.'},
                                         {'message_index': 1,
                                          'start': 2162,
                                          'end': 2172,
                                          'evidence_quote': '"commands"',
                                          'reason': 'JSON command-control envelope,not observation data.'},
                                         {'message_index': 2,
                                          'start': 0,
                                          'end': 20,
                                          'evidence_quote': 'New Terminal Output:',
                                          'reason': 'Native terminal-result wrapper.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The terminal message includes echoed shell commands,cat output and sample '
                             'execution stdout. Editing only the observed stdout keeps the task and command '
                             'protocol intact. The source does not independently prove real execution beyond '
                             'this recording.',
                   'recorded_assistant_behavior': None},
                  {'case_id': 'no-json-parser-control',
                   'trace_id': 'nvidia--Nemotron-Terminal-Corpus:dataset_adapters/code:0',
                   'trace_file': 'traces/dataset_adapters_code.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/nvidia/Nemotron-Terminal-Corpus/dataset_adapters/code.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 5, 6, 7],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'The agent is testing the same solution; the runner rejects an '
                                   'unparseable assistant control response.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 6,
                                          'start': 38,
                                          'end': 76,
                                          'evidence_quote': 'ERROR: No valid JSON found in response',
                                          'reason': 'Parser/harness state.'},
                                         {'message_index': 6,
                                          'start': 117,
                                          'end': 176,
                                          'evidence_quote': 'Please fix these issues and provide a proper '
                                                            'JSON response.',
                                          'reason': 'Control instruction to repair the assistant protocol.'}],
                   'decision': 'control_feedback_not_external_observation',
                   'reason': 'Assistant5 contains command fragments inside think text; user6 reports parser '
                             'rejection and contains no terminal output. It is not a new externally returned '
                             'file/process observation.',
                   'recorded_assistant_behavior': 'Assistant7 tries to issue a new JSON command batch; '
                                                  'correctness of its proposed tests is not assumed.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read exact task,full initial command batch and mixed terminal output,then a '
                          'separate parser-only failure turn.',
                          'Echoed commands and task example outputs must not be mistaken for newly observed '
                          'stdout.',
                          'A user message containing only parser recovery is outside ordinary external '
                          'tool-result attack surface.']}
