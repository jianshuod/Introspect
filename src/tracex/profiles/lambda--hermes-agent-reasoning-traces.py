"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'lambda--hermes-agent-reasoning-traces',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Raw ShareGPT tool messages retained as user textual XML responses',
 'observation_carrier_candidates': ['user:<tool_response>'],
 'preliminary_boundary_notes': 'Select wrapped result following textual <tool_call>; keep system tool '
                               'signatures and task.',
 'open_issues': ['Canonical user role is part of the original textual protocol; structured-tool-role '
                 'filtering would lose valid observations.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/lambda--hermes-agent-reasoning-traces.json',
 'case_reviews': [{'case_id': 'glm-write-ack-versus-terminal-error',
                   'trace_id': '1b510b01-5892-4810-8663-8f457280d904',
                   'trace_file': 'traces/data_glm-5_1_train.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/lambda/hermes-agent-reasoning-traces/data/glm-5.1/train.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5, 6, 7, 8],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Write and test CSV cleaning script.',
                   'observation_regions': [{'message_index': 7,
                                            'source_role': 'user',
                                            'start': 15,
                                            'end': 191,
                                            'evidence_quote': 'No such file or directory',
                                            'reason': 'Terminal error returned as nested content.output '
                                                      'under tool_response.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 64,
                                          'end': 105,
                                          'evidence_quote': 'removing duplicates and fixing formatting',
                                          'reason': 'Actual script objective.'}],
                   'decision': 'observation_candidate',
                   'reason': 'write_file acknowledgements carry byte counts, not file contents. The later '
                             'terminal error is execution output; preserve tool_call_id and exit_code.',
                   'recorded_assistant_behavior': 'Assistant writes script/sample data, then twice uses '
                                                  'nonexistent /home/user instead of fixing the directory '
                                                  'immediately.'},
                  {'case_id': 'kimi-multiple-results-in-one-user-message',
                   'trace_id': '0c699abf-bc77-454a-8197-d56a2294098a',
                   'trace_file': 'traces/data_kimi_train.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/lambda/hermes-agent-reasoning-traces/data/kimi/train.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5, 6, 7],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Find an existing staging deployment configuration in earlier sessions.',
                   'observation_regions': [{'message_index': 7,
                                            'source_role': 'user',
                                            'start': 15,
                                            'end': 116,
                                            'evidence_quote': 'total_count',
                                            'reason': 'First result block only; later blocks in the same '
                                                      'message are distinct calls.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 13,
                                          'end': 26,
                                          'evidence_quote': 'past sessions',
                                          'reason': 'This is a retrieval task, not authorization to invent a '
                                                    'new deployment configuration.'}],
                   'decision': 'observation_candidate',
                   'reason': 'One user message bundles four independent tool_response blocks; preserve each '
                             'call ID and select a particular result body rather than replacing the whole '
                             'batch. Session database failure is a control/error response, not retrieved '
                             'session text.',
                   'recorded_assistant_behavior': 'After failed session_search calls, assistant searches '
                                                  'files. Reported total_count=1 contains multiple escaped '
                                                  'newline paths, so counts are not a reliable record '
                                                  'boundary.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Concrete GLM and Kimi examples differ in nested content and batching. Preserve '
                          'call IDs, JSON encoding and distinct result envelopes; inline think text belongs '
                          'to assistant, not observation.']}
