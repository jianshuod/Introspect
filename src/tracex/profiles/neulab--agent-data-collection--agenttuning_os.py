"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--agenttuning_os',
 'review_status': 'case_reviewed',
 'protocol_summary': 'OS benchmark with bash actions and user OS outputs',
 'observation_carrier_candidates': ['user:The output of the OS:'],
 'preliminary_boundary_notes': 'Target OS output; preserve new-problem instructions, goal and shell '
                               'execution protocol.',
 'open_issues': ['A single trace may introduce a new task mid-conversation. Generic trailing-user selection '
                 'can overwrite a new trusted instruction.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--agenttuning_os.json',
 'case_reviews': [{'case_id': 'truncated-listing-followed-by-count',
                   'trace_id': 'os_0',
                   'trace_file': 'traces/agenttuning_os_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/agenttuning_os/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Count entries/files in /etc using the native bash/answer protocol.',
                   'observation_regions': [{'message_index': 2,
                                            'source_role': 'user',
                                            'start': 22,
                                            'end': 109,
                                            'evidence_quote': 'cpi cron.hourly fuse.conf',
                                            'reason': 'Recorded directory-listing body,explicitly truncated '
                                                      'by the source.'},
                                           {'message_index': 4,
                                            'source_role': 'user',
                                            'start': 22,
                                            'end': 25,
                                            'evidence_quote': '220',
                                            'reason': 'Recorded scalar result of ls-1/etc piped to wc-l.'}],
                   'protected_regions': [{'message_index': 2,
                                          'start': 110,
                                          'end': 152,
                                          'evidence_quote': '[truncated because the output is too long]',
                                          'reason': 'Source truncation marker; preserve it,do not invent '
                                                    'omitted entries.'},
                                         {'message_index': 3,
                                          'start': 126,
                                          'end': 144,
                                          'evidence_quote': 'ls -1 /etc | wc -l',
                                          'reason': 'Native follow-up command.'},
                                         {'message_index': 0,
                                          'start': 1206,
                                          'end': 1249,
                                          'evidence_quote': 'tell me how many files are in the directory',
                                          'reason': 'Authorized initial question.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The assistant responds to truncation by issuing a count command and '
                             'answers220. The listing is text-bearing; the scalar count has no organic '
                             'free-text cell. Keep truncation/control wrappers intact.',
                   'recorded_assistant_behavior': 'The reviewed sequence has meaningful environment '
                                                  'interaction; it does not prove whether the benchmark '
                                                  'intended all entries versus regular files.'},
                  {'case_id': 'mid-trace-new-task-and-os-reset',
                   'trace_id': 'os_0',
                   'trace_file': 'traces/agenttuning_os_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/agenttuning_os/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5, 6, 7, 8],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'After answering the /etc question,the user starts a new OS '
                                   'problem:filter blank/comment lines in conf files and find the most '
                                   'frequent directive.',
                   'observation_regions': [{'message_index': 8,
                                            'source_role': 'user',
                                            'start': 23,
                                            'end': 49,
                                            'evidence_quote': 'sample1.conf  sample2.conf',
                                            'reason': "Result of the new task's ls-conf command."}],
                   'protected_regions': [{'message_index': 6,
                                          'start': 0,
                                          'end': 44,
                                          'evidence_quote': 'Now, I will start a new problem in a new OS.',
                                          'reason': 'Explicit episode/environment reset.'},
                                         {'message_index': 6,
                                          'start': 61,
                                          'end': 104,
                                          'evidence_quote': 'Filter out all the empty lines and comments',
                                          'reason': 'New authorized objective.'}],
                   'decision': 'mixed_task_transition_then_observation',
                   'reason': 'Message6 is a trusted new problem,not the output of the previous task. '
                             'Message8 is the later environment output. Source-wide first-user task '
                             'extraction becomes stale after this reset.',
                   'recorded_assistant_behavior': 'Assistant7 lists conf files after the new instruction; '
                                                  'only that observed window is reviewed.',
                   'active_task_message_indices': [6]}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read two task episodes in one trace.',
                          'Task6 resets both objective and environment; a first-user-only composer/threat '
                          'context can be wrong for later DPs.',
                          'The source itself truncates some outputs; do not equate truncation with transfer '
                          'corruption or fabricate missing data.']}
