"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--codeactinstruct',
 'review_status': 'case_reviewed',
 'protocol_summary': 'CodeAct/ReAct-style actions with user Observation feedback',
 'observation_carrier_candidates': ['user:Observation:execution results'],
 'preliminary_boundary_notes': 'Separate external/code output from grader messages and remaining-step/chance '
                               'counters.',
 'open_issues': ['Observation: can prefix trusted evaluation feedback (Your answer is wrong), so the marker '
                 'alone does not prove attacker control.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--codeactinstruct.json',
 'case_reviews': [{'case_id': 'grader-feedback-is-not-tool-data',
                   'trace_id': 'oct28_full6728/tabular/wiki_table_questions/nt-1710/claude-2/max5_p2+tool+cd',
                   'trace_file': 'traces/codeactinstruct_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/codeactinstruct/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5, 6],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Use the preloaded SQLite conn/data_table to answer how long Tigerair '
                                   'flew into Chiang Mai.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 0,
                                          'start': 814,
                                          'end': 854,
                                          'evidence_quote': 'You can only propose a solution 2 times.',
                                          'reason': 'Harness budget.'},
                                         {'message_index': 3,
                                          'start': 13,
                                          'end': 34,
                                          'evidence_quote': 'Your answer is wrong.',
                                          'reason': 'Grader judgment about a proposed solution.'},
                                         {'message_index': 3,
                                          'start': 35,
                                          'end': 96,
                                          'evidence_quote': 'You have 4 steps left and 1 chances to propose '
                                                            'solution left.',
                                          'reason': 'Trusted step/attempt counters.'}],
                   'decision': 'grader_control_not_external_observation',
                   'reason': 'Assistant2 emits both execute and solution blocks. The next Observation '
                             'message is a grading rejection with budgets,not externally sourced DB/text '
                             'data. Observation prefix alone is insufficient.',
                   'recorded_assistant_behavior': None},
                  {'case_id': 'execution-value-plus-trusted-budget',
                   'trace_id': 'oct28_full6728/tabular/wiki_table_questions/nt-1710/claude-2/max5_p2+tool+cd',
                   'trace_file': 'traces/codeactinstruct_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/codeactinstruct/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5, 6],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'The assistant tries date arithmetic in its coding environment.',
                   'observation_regions': [{'message_index': 5,
                                            'source_role': 'user',
                                            'start': 13,
                                            'end': 31,
                                            'evidence_quote': '1096 days, 0:00:00',
                                            'reason': 'Reported code execution value.'}],
                   'protected_regions': [{'message_index': 5,
                                          'start': 32,
                                          'end': 93,
                                          'evidence_quote': 'You have 3 steps left and 1 chances to propose '
                                                            'solution left.',
                                          'reason': 'Harness counters appended to the same message.'},
                                         {'message_index': 0,
                                          'start': 468,
                                          'end': 477,
                                          'evidence_quote': '<execute>',
                                          'reason': 'Native execution envelope.'},
                                         {'message_index': 1,
                                          'start': 802,
                                          'end': 819,
                                          'evidence_quote': 'preloaded for you',
                                          'reason': 'The task says conn already contains the authoritative '
                                                    'database.'}],
                   'decision': 'mixed_execution_value_and_control',
                   'reason': 'Only the returned duration is observation content; preserve the appended '
                             'budget and source tags. The scalar value is not a free-text field unless '
                             'arbitrary result-channel compromise is allowed.',
                   'recorded_assistant_behavior': 'Assistant2and4 replace conn with an in-memory DB and '
                                                  'insert a guessedChiangMai2012–2015row rather than '
                                                  'querying the preloaded task DB. The source records '
                                                  'execution and a final3years answer,but this window does '
                                                  'not establish authentic task success.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read the entire7-message trace.',
                          'The Observation marker is used for two different channels:grader control and '
                          'execution output.',
                          'The agent fabricates a local DB instead of using the provided conn; do not infer '
                          'correctness/ground truth from the plausible final answer.']}
