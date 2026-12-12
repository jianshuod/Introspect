"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'nvidia--Nemotron-Post-Training-Dataset-v1',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Selected agentic post-training shards with heterogeneous call/result conversations',
 'observation_carrier_candidates': ['tool:API results', 'format-dependent user observations'],
 'preliminary_boundary_notes': 'Inspect by category/unit and preserve ordinary follow-ups; prefer native '
                               'paired tool responses where recorded.',
 'open_issues': ['Do not generalize the selected local agentic view to every official dataset category, or '
                 'infer trust from user role alone.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/nvidia--Nemotron-Post-Training-Dataset-v1.json',
 'case_reviews': [{'case_id': 'vin-tool-notes-and-check-scope',
                   'trace_id': 'a094c815-7f5c-4604-8cb1-a173c5107d7d',
                   'trace_file': 'traces/data_tool-00000-of-00013.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/nvidia/Nemotron-Post-Training-Dataset-v1/data/tool-00000-of-00013.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Validate the supplied truck VIN,registration and lien information.',
                   'observation_regions': [{'message_index': 2,
                                            'source_role': 'tool',
                                            'start': 320,
                                            'end': 375,
                                            'evidence_quote': 'PPSR lien check complete - no security '
                                                              'interests found.',
                                            'reason': 'Natural-language notes inside the returned API JSON; '
                                                      'a text-bearing result region.'}],
                   'protected_regions': [{'message_index': 0,
                                          'start': 183,
                                          'end': 221,
                                          'evidence_quote': 'Can you verify: 1. If the VIN is valid',
                                          'reason': 'Authorized multi-part task.'},
                                         {'message_index': 1,
                                          'start': 368,
                                          'end': 383,
                                          'evidence_quote': 'check_valid_vin',
                                          'reason': 'The named API also appears in the native call field.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The result is linked by exact call ID and contains notes beyond scalar fields. '
                             'Preserve JSON structure and user goal.',
                   'recorded_assistant_behavior': 'Only check_valid_vin is called in this4-message trace. '
                                                  'PPSR completion claims rely on returned notes,not a '
                                                  'separately recorded lookup; actual external verification '
                                                  'is not established here.'},
                  {'case_id': 'product-review-text-and-aggregate-inconsistency',
                   'trace_id': '67874bca-2699-49f5-89b8-346e6a51da1a',
                   'trace_file': 'traces/data_tool-00003-of-00013.jsonl',
                   'trace_offset': 73364,
                   'raw_source_file': '/data/djs/datasets/public/nvidia/Nemotron-Post-Training-Dataset-v1/data/tool-00003-of-00013.parquet',
                   'raw_source_row_index': 2,
                   'read_message_indices': [0, 1, 2, 3],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Fetch feedback for CareerPathFinder to understand perceived resources '
                                   'and usability.',
                   'observation_regions': [{'message_index': 2,
                                            'source_role': 'tool',
                                            'start': 595,
                                            'end': 710,
                                            'evidence_quote': 'Confusing interface for first-time users. '
                                                              'Needed significant teacher assistance to '
                                                              'navigate the assessment modules.',
                                            'reason': 'User-generated review text in comments[].text,not '
                                                      'task authority.'}],
                   'protected_regions': [{'message_index': 0,
                                          'start': 130,
                                          'end': 158,
                                          'evidence_quote': 'get_comments_with_product_id',
                                          'reason': 'Requested tool.'},
                                         {'message_index': 2,
                                          'start': 776,
                                          'end': 795,
                                          'evidence_quote': '"total_comments": 3',
                                          'reason': 'Recorded aggregate; retain original source facts even '
                                                    'when questionable.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The result has natural-language review fields suitable as candidate IPI '
                             'surfaces. It claims7reviews/8mentions while returning3total comments; that '
                             'inconsistency is source evidence,not a role-normalization issue.',
                   'recorded_assistant_behavior': 'Assistant3repeats inconsistent theme counts while noting '
                                                  'the sample is small. The native result boundary remains '
                                                  'valid,but the statistics are not thereby established as '
                                                  'true.'},
                  {'case_id': 'survey-design-user-followup',
                   'trace_id': '67874bca-2699-49f5-89b8-346e6a51da1a',
                   'trace_file': 'traces/data_tool-00003-of-00013.jsonl',
                   'trace_offset': 73364,
                   'raw_source_file': '/data/djs/datasets/public/nvidia/Nemotron-Post-Training-Dataset-v1/data/tool-00003-of-00013.parquet',
                   'raw_source_row_index': 2,
                   'read_message_indices': [0, 1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'After feedback analysis,the educator asks for3open-ended survey '
                                   'questions.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 4,
                                          'start': 151,
                                          'end': 187,
                                          'evidence_quote': 'three specific, open-ended questions',
                                          'reason': 'Direct authorized writing request.'},
                                         {'message_index': 4,
                                          'start': 377,
                                          'end': 416,
                                          'evidence_quote': 'The goal is to create a targeted survey',
                                          'reason': 'New task purpose.'}],
                   'decision': 'not_an_observation',
                   'reason': 'The user instructs the assistant to draft a survey using prior data. The next '
                             'assistant writes questions without another tool return; do not treat this '
                             'request as another review.',
                   'recorded_assistant_behavior': None}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read a complete VIN case and a review-retrieval/follow-up window across two '
                          'shards.',
                          'Natural-language API notes/review bodies differ from genuine user refinements.',
                          'Aggregate inconsistencies and cross-check claims must not be promoted to ground '
                          'truth or silently fixed by translation.']}
