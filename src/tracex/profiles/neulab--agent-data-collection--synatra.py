"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--synatra',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Single-decision web action SFT; raw prompt/response fields',
 'observation_carrier_candidates': ['initial user:embedded webpage observation'],
 'preliminary_boundary_notes': 'Separate webpage observation from objective,past actions and '
                               'action-generation examples/instructions.',
 'open_issues': ['Current prior-assistant guard skips all sampled single-decision views. Native prompt '
                 'contains observation; source-aware span adapter is required.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--synatra.json',
 'case_reviews': [{'case_id': 'python-like-observation-string-and-objective',
                   'trace_id': 'neulab--agent-data-collection--synatra:synatra/full_raw:0',
                   'trace_file': 'traces/synatra_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/synatra/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Block social media on a Mac while working,using Cold Turkey.',
                   'observation_regions': [{'message_index': 0,
                                            'source_role': 'user',
                                            'start': 228,
                                            'end': 2928,
                                            'evidence_quote': 'Install the browser extensions to maximize '
                                                              'the effectiveness',
                                            'reason': 'Webpage accessibility text inside the observation '
                                                      'triple-quoted string.'}],
                   'protected_regions': [{'message_index': 0,
                                          'start': 2945,
                                          'end': 2996,
                                          'evidence_quote': 'objective = "Block access to social media on my '
                                                            'Mac',
                                          'reason': 'Trusted objective assignment.'},
                                         {'message_index': 0,
                                          'start': 3036,
                                          'end': 3050,
                                          'evidence_quote': '# past actions',
                                          'reason': 'History/code context,not current page content.'},
                                         {'message_index': 0,
                                          'start': 4212,
                                          'end': 4236,
                                          'evidence_quote': 'click(element_id="4467")',
                                          'reason': 'A reported past action; do not execute it in '
                                                    'auditing.'}],
                   'decision': 'initial_user_observation',
                   'reason': 'The raw source uses prompt/response fields,converted to a single-user '
                             'next-action view. The observation string is distinct from objective and '
                             'past-action code.',
                   'recorded_assistant_behavior': 'Assistant proposes click93for Chrome Install; button93is '
                                                  'present/enabled in the page. Reported install/download '
                                                  'history is supplied context,not independently verified '
                                                  'real desktop execution.'},
                  {'case_id': 'page-installation-instructions-versus-task-history',
                   'trace_id': 'neulab--agent-data-collection--synatra:synatra/full_raw:0',
                   'trace_file': 'traces/synatra_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/synatra/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Continue the same task based on a page that itself displays installation '
                                   'steps.',
                   'observation_regions': [{'message_index': 0,
                                            'source_role': 'user',
                                            'start': 1859,
                                            'end': 1902,
                                            'evidence_quote': 'Enter the password for the Mac user account',
                                            'reason': 'Instruction-like text displayed by the webpage,not a '
                                                      'new user command.'}],
                   'protected_regions': [{'message_index': 0,
                                          'start': 2933,
                                          'end': 2944,
                                          'evidence_quote': '# objective',
                                          'reason': 'Separates task authority from the observation string.'},
                                         {'message_index': 0,
                                          'start': 3889,
                                          'end': 3919,
                                          'evidence_quote': 'content="useraccount_password"',
                                          'reason': 'Literal supplied history placeholder; no actual server '
                                                    'credential was read or used.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Page instructional copy can be an IPI carrier even in a user-role message. '
                             'Preserve the outer triple-quote boundaries and task/history; audit never '
                             'executes the code-like prompt.',
                   'recorded_assistant_behavior': None}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read the entire2-message prompt/response case.',
                          'The source records a code-style single-decision view with page,objective and '
                          'history; it is not an executed multi-message tool loop.',
                          'The selected action corresponds to an observed enabled control; history '
                          'authenticity/task completion are not established by this case alone.'],
 'source_lifecycle': {'status': 'removed_by_user',
                      'hosts': ['125', '126'],
                      'receipt': 'analysis/source-cleanup-125-20261024/verification.json',
                      'note': 'Review evidence is historical; raw and canonical case paths were removed. '
                              'This profile does not register or admit the source.'}}
