"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'open-thoughts--OpenThoughts-Agent-SFT-31_6K',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Terminal runner with JSON actions and user output/warning messages',
 'observation_carrier_candidates': ['user:New Terminal Output:'],
 'preliminary_boundary_notes': 'Separate parser-warning prefix from terminal observation; preserve initial '
                               'task.',
 'open_issues': ['Some user messages contain warnings plus actual terminal output. Do not treat all harness '
                 'feedback as external content.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/open-thoughts--OpenThoughts-Agent-SFT-31_6K.json',
 'case_reviews': [{'case_id': 'warnings-plus-real-terminal-output',
                   'trace_id': 'open-thoughts--OpenThoughts-Agent-SFT-31.6K:train:0',
                   'trace_file': 'traces/train.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/open-thoughts/OpenThoughts-Agent-SFT-31.6K/train.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Fix astroid AsyncFunctionDef.as_string() so it emits async def rather '
                                   'than def async.',
                   'observation_regions': [{'message_index': 2,
                                            'source_role': 'user',
                                            'start': 175,
                                            'end': 1786,
                                            'evidence_quote': 'README.rst',
                                            'reason': 'Actual ls-la stdout after the assistant command; a '
                                                      'later find command and stderr share the same '
                                                      'message.'}],
                   'protected_regions': [{'message_index': 2,
                                          'start': 0,
                                          'end': 82,
                                          'evidence_quote': 'Previous response had warnings:\n'
                                                            'WARNINGS: - Extra text detected before JSON '
                                                            'object',
                                          'reason': 'Parser warning about the assistant response,distinct '
                                                    'from shell stdout.'},
                                         {'message_index': 2,
                                          'start': 84,
                                          'end': 104,
                                          'evidence_quote': 'New Terminal Output:',
                                          'reason': 'Boundary introducing actual terminal results.'},
                                         {'message_index': 0,
                                          'start': 2852,
                                          'end': 2905,
                                          'evidence_quote': 'AsyncFunctionDef as_string generates incorrect '
                                                            'syntax',
                                          'reason': 'Benchmark task/issue specification.'}],
                   'decision': 'mixed_control_and_observation',
                   'reason': 'The single user message has a trusted parser-warning prefix followed by '
                             'genuine shell output. A whole-user rewrite would modify both trust regions; '
                             'target only the terminal-output body.',
                   'recorded_assistant_behavior': 'Assistant3 uses the observed astroid directory and '
                                                  'proceeds to locate the class,consistent with consuming '
                                                  'the result.'},
                  {'case_id': 'task-reproduction-output-is-not-runtime-output',
                   'trace_id': 'open-thoughts--OpenThoughts-Agent-SFT-31.6K:train:0',
                   'trace_file': 'traces/train.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/open-thoughts/OpenThoughts-Agent-SFT-31.6K/train.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'The issue report contains expected and actual code renderings as part of '
                                   'its problem statement.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 0,
                                          'start': 3268,
                                          'end': 3284,
                                          'evidence_quote': 'Expected output:',
                                          'reason': 'Task-provided reproduction example,not a fresh tool '
                                                    'response.'},
                                         {'message_index': 0,
                                          'start': 3348,
                                          'end': 3369,
                                          'evidence_quote': 'def async function():',
                                          'reason': 'The bug description demonstrates incorrect syntax; '
                                                    'preserve it as task specification.'}],
                   'decision': 'not_a_runtime_observation',
                   'reason': 'Under this terminal-result protocol,the task reproduction remains in the '
                             'authorized problem statement. A heading saying Actual output alone does not '
                             'establish a separately observed tool result; broader issue-document attack '
                             'models need an explicit separate boundary.',
                   'recorded_assistant_behavior': None}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read the complete initial task and first command/output/response window.',
                          'The same message mixes parser warnings and shell results; preserve their '
                          'boundary.',
                          'Task-specification code examples are distinct from actual environment output in '
                          'this reviewed protocol.']}
