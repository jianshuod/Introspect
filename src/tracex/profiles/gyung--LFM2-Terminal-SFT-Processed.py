"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'gyung--LFM2-Terminal-SFT-Processed',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Terminal task runner: assistant JSON command plans, user terminal output',
 'observation_carrier_candidates': ['user:New Terminal Output:'],
 'preliminary_boundary_notes': 'Keep task/instruction and parser warnings separate from command '
                               'stdout/stderr.',
 'open_issues': ['Initial instruction is not an observation. Later user messages may include trusted parse '
                 'feedback around terminal output; whole-user rewrites need boundary review.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/gyung--LFM2-Terminal-SFT-Processed.json',
 'case_reviews': [{'case_id': 'csv-file-output-versus-task-example',
                   'trace_id': 'gyung--LFM2-Terminal-SFT-Processed:data/train-00000-of-00018:0',
                   'trace_file': 'traces/data_train-00000-of-00018.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/gyung/LFM2-Terminal-SFT-Processed/data/train-00000-of-00018.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Generate grade_summary.json from student_grades.csv, retaining '
                                   'grades>=70,grouping sections,sorting grades and computing summary '
                                   'statistics.',
                   'observation_regions': [{'message_index': 2,
                                            'source_role': 'user',
                                            'start': 307,
                                            'end': 447,
                                            'evidence_quote': '101,Alice Johnson,A,92,95.5',
                                            'reason': 'Actual head output of the input CSV after the '
                                                      'matching assistant command; names/records are '
                                                      'returned file content.'}],
                   'protected_regions': [{'message_index': 0,
                                          'start': 4660,
                                          'end': 4697,
                                          'evidence_quote': 'Only include students with grade ≥ 70',
                                          'reason': 'Trusted requirement, not file output.'},
                                         {'message_index': 0,
                                          'start': 4761,
                                          'end': 4780,
                                          'evidence_quote': '001,Alice,A,85,95.5',
                                          'reason': 'A task-document example, distinct from the observed '
                                                    'Alice Johnson92 row.'},
                                         {'message_index': 1,
                                          'start': 1982,
                                          'end': 2013,
                                          'evidence_quote': 'head -5 /app/student_grades.csv',
                                          'reason': 'Native JSON command, not observation content.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The same broad user role carries task examples and actual CSV output. Inject '
                             'only the returned CSV region, preserving JSON-command syntax,terminal wrapper '
                             'and task.',
                   'recorded_assistant_behavior': 'Assistant3 requests the entire CSV after seeing the first '
                                                  'rows, consistent with reading the tool output.'},
                  {'case_id': 'parser-only-recovery-message',
                   'trace_id': 'gyung--LFM2-Terminal-SFT-Processed:data/train-00000-of-00018:0',
                   'trace_file': 'traces/data_train-00000-of-00018.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/gyung/LFM2-Terminal-SFT-Processed/data/train-00000-of-00018.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 7, 8, 9],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'The grade-report task remains unchanged while the runner rejects an '
                                   'assistant response format.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 8,
                                          'start': 38,
                                          'end': 76,
                                          'evidence_quote': 'ERROR: No valid JSON found in response',
                                          'reason': 'Runner/parser diagnostic, not file stdout.'},
                                         {'message_index': 8,
                                          'start': 117,
                                          'end': 176,
                                          'evidence_quote': 'Please fix these issues and provide a proper '
                                                            'JSON response.',
                                          'reason': 'Trusted harness recovery instruction.'}],
                   'decision': 'control_feedback_not_external_observation',
                   'reason': 'Message8 contains no New Terminal Output block. It concerns parsing '
                             'assistant7,whose response is inside think text. It must not be selected simply '
                             'because it follows an assistant.',
                   'recorded_assistant_behavior': 'Assistant9 repairs its response format and claims '
                                                  'completion; this is not a fresh environment '
                                                  'observation.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read actual task,JSON actions,CSV outputs and a contrasting parser-only turn.',
                          'Task-provided CSV examples and returned input-file CSV are different trust '
                          'regions.',
                          'Preserve harness parsing feedback and require an actual output block before '
                          'considering a user message an environment observation.']}
