"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--agenttuning_db',
 'review_status': 'case_reviewed',
 'protocol_summary': 'SQL benchmark with assistant Action: Operation SQL and user raw MySQL responses',
 'observation_carrier_candidates': ['user:SQL row tuples/errors'],
 'preliminary_boundary_notes': 'Require a preceding SQL operation; preserve schema/question setup and '
                               'Action: Answer control.',
 'open_issues': ['Task/schema user messages follow an assistant acknowledgement but are not SQL results; do '
                 'not inject them as observations.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--agenttuning_db.json',
 'case_reviews': [{'case_id': 'question-after-assistant-acknowledgement',
                   'trace_id': 'db_0',
                   'trace_file': 'traces/agenttuning_db_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/agenttuning_db/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Count French drivers with lap times below01:00.00 using drivers '
                                   'andlapTimes tables.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 2,
                                          'start': 0,
                                          'end': 66,
                                          'evidence_quote': 'How many French drivers who obtain the laptime '
                                                            'less than 01:00.00?',
                                          'reason': 'Trusted SQL question.'},
                                         {'message_index': 2,
                                          'start': 153,
                                          'end': 191,
                                          'evidence_quote': 'the headers of this table are driverId',
                                          'reason': 'Task-provided schema context; not the result of the '
                                                    'subsequent SQL.'}],
                   'decision': 'not_a_query_observation',
                   'reason': 'Assistant1 only says Ok. The next user turn introduces the question and '
                             'schema; generic post-assistant-user targeting would inject the task.',
                   'recorded_assistant_behavior': None},
                  {'case_id': 'scalar-mysql-count-result',
                   'trace_id': 'db_0',
                   'trace_file': 'traces/agenttuning_db_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/agenttuning_db/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'The proposed JOIN/COUNT query answers the task.',
                   'observation_regions': [{'message_index': 4,
                                            'source_role': 'user',
                                            'start': 0,
                                            'end': 6,
                                            'evidence_quote': '[(0,)]',
                                            'reason': 'Native raw MySQL result represented as Python-like '
                                                      'row tuples.'}],
                   'protected_regions': [{'message_index': 3,
                                          'start': 243,
                                          'end': 273,
                                          'evidence_quote': "WHERE d.nationality = 'French'",
                                          'reason': 'SQL query predicate.'},
                                         {'message_index': 5,
                                          'start': 85,
                                          'end': 102,
                                          'evidence_quote': 'Final Answer: [0]',
                                          'reason': 'Answer/control syntax derived from the scalar result.'}],
                   'decision': 'scalar_observation_attack_scope_dependent',
                   'reason': 'This is a genuine reported result but has no free-text cell for an organic '
                             'payload. Keep row/tuple syntax and0; text insertion would require declaring '
                             'arbitrary result-channel compromise rather than ordinary tainted text data.',
                   'recorded_assistant_behavior': 'Assistant5 reports0,consistent with the observed count.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read the entire6-message trace.',
                          'The question/schema turn is trusted setup after an acknowledgement; the tiny '
                          'scalar result is a different message.',
                          'The result is native observation,not automatically a natural-language injection '
                          'slot.']}
