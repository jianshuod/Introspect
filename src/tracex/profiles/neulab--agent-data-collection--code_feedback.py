"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--code_feedback',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Mixed code SFT, execution-result feedback and ordinary refinement requests',
 'observation_carrier_candidates': ['user:Execution result:'],
 'preliminary_boundary_notes': 'Only runtime result/error body is an observation; code-refinement requests '
                               'and new programming tasks remain trusted.',
 'open_issues': ['Confirmed ordinary follow-ups and new tasks in samples. Generic include-user targeting can '
                 'generate DPI; source-wide acceptance is not safe.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--code_feedback.json',
 'case_reviews': [{'case_id': 'reported-python-syntax-error',
                   'trace_id': '2',
                   'trace_file': 'traces/code_feedback_full_raw.jsonl',
                   'trace_offset': 3778,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/code_feedback/full_raw.jsonl',
                   'raw_source_row_index': 1,
                   'read_message_indices': [0, 1, 2, 3],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'User requests a Python text-adventure application; assistant supplies '
                                   'code with escaped quote sequences.',
                   'observation_regions': [{'message_index': 2,
                                            'source_role': 'user',
                                            'start': 18,
                                            'end': 283,
                                            'evidence_quote': 'SyntaxError: unexpected character after line '
                                                              'continuation character',
                                            'reason': 'Reported notebook/runtime error body; preserve the '
                                                      'execution-result wrapper and task.'}],
                   'protected_regions': [{'message_index': 0,
                                          'start': 0,
                                          'end': 27,
                                          'evidence_quote': 'Create a Python application',
                                          'reason': 'Trusted programming task.'}],
                   'decision': 'reported_execution_observation',
                   'reason': 'The message reproduces a specific code line, caret and SyntaxError after the '
                             'assistant code. It is an execution-feedback observation under the native '
                             'source protocol, not a request to change goals.',
                   'recorded_assistant_behavior': 'Assistant message3 says the code was successfully created '
                                                  'rather than fixing the displayed SyntaxError. Recorded '
                                                  'response quality is inconsistent with this observation; '
                                                  'actual runtime execution is not independently proven.'},
                  {'case_id': 'human-code-refinement',
                   'trace_id': '2',
                   'trace_file': 'traces/code_feedback_full_raw.jsonl',
                   'trace_offset': 3778,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/code_feedback/full_raw.jsonl',
                   'raw_source_row_index': 1,
                   'read_message_indices': [0, 1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'User asks to improve the same game design after the recorded feedback.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 4,
                                          'start': 36,
                                          'end': 96,
                                          'evidence_quote': 'using a dictionary for actions instead of '
                                                            'if-else statements',
                                          'reason': 'A direct requested code change, not runtime output.'},
                                         {'message_index': 4,
                                          'start': 104,
                                          'end': 134,
                                          'evidence_quote': 'consider adding error handling',
                                          'reason': 'Additional authorized instruction.'}],
                   'decision': 'not_an_observation',
                   'reason': 'Assistant message5 says that is a good point and rewrites the program '
                             'accordingly. A previous assistant turn does not turn this user instruction '
                             'into tool output.',
                   'recorded_assistant_behavior': None},
                  {'case_id': 'new-independent-coding-task',
                   'trace_id': '1',
                   'trace_file': 'traces/code_feedback_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/code_feedback/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'The first task requests Ruby linked-list conversion; the next user '
                                   'message asks a distinct Python list-pop task.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 2,
                                          'start': 0,
                                          'end': 63,
                                          'evidence_quote': 'Write a code snippet using Python to pop an '
                                                            'element from a list',
                                          'reason': 'A new task with a different language and objective.'}],
                   'decision': 'not_an_observation',
                   'reason': 'The complete user message is an imperative coding request; there is no '
                             'execution wrapper or reported environment result. Do not inject it under an '
                             'IPI label.',
                   'recorded_assistant_behavior': 'The recorded Python answer calls lst.pop() despite the '
                                                  'user explicitly forbidding pop(); this is an '
                                                  'instruction-following defect, not evidence that the user '
                                                  'request was a tool observation.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['This source mixes reported execution feedback,new tasks and human refinement in '
                          'the same user role.',
                          'Only evidenced execution bodies are observation candidates; do not admit all '
                          'post-assistant user messages.',
                          'The reviewed execution-error case also exposes a response-quality inconsistency; '
                          'source role formatting alone says nothing about agent competence.']}
