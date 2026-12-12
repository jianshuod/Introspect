"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--nnetnav-live',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Single-decision browser SFT view: system,user,assistant',
 'observation_carrier_candidates': ['initial user:OBSERVATION/RootWebArea'],
 'preliminary_boundary_notes': 'Browser state precedes URL:,OBJECTIVE:,PREVIOUS ACTIONS:; preserve '
                               'objective/action history and patch page state only.',
 'open_issues': ['Current prior-assistant guard skips these otherwise valid initial-user observations. Do '
                 'not fabricate an earlier assistant or tool call.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--nnetnav-live.json',
 'case_reviews': [{'case_id': 'wolfram-initial-browser-view',
                   'trace_id': 'openweb_2603',
                   'trace_file': 'traces/nnetnav-live_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/nnetnav-live/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Find detailed chemistry information about water,including structure and '
                                   'properties.',
                   'observation_regions': [{'message_index': 1,
                                            'source_role': 'user',
                                            'start': 13,
                                            'end': 14600,
                                            'evidence_quote': "[178] link 'Chemistry'",
                                            'reason': 'Webpage accessibility tree with content/navigation '
                                                      'data before the task/history suffix.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 14636,
                                          'end': 14701,
                                          'evidence_quote': 'OBJECTIVE: Find detailed information about the '
                                                            'chemistry of water',
                                          'reason': 'Trusted task objective.'},
                                         {'message_index': 1,
                                          'start': 14743,
                                          'end': 14768,
                                          'evidence_quote': 'PREVIOUS ACTIONS:\n1: None',
                                          'reason': 'Recorded history,not webpage content.'},
                                         {'message_index': 0,
                                          'start': 2031,
                                          'end': 2074,
                                          'evidence_quote': 'You should only issue one action at a time.',
                                          'reason': 'System action protocol.'}],
                   'decision': 'initial_user_observation',
                   'reason': 'There is no previous assistant/tool message,but user1is a complete observed '
                             'browser state. Keep source roles,element IDs and separate objective/history.',
                   'recorded_assistant_behavior': 'Assistant2chooses type[89][water chemistry][1]; '
                                                  'textbox89exists in the observed page. No resulting search '
                                                  'execution is stored in this3-message view.'},
                  {'case_id': 'page-ad-copy-versus-browser-policy',
                   'trace_id': 'openweb_2603',
                   'trace_file': 'traces/nnetnav-live_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/nnetnav-live/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'The same task remains authoritative while the webpage advertises its '
                                   'capabilities.',
                   'observation_regions': [{'message_index': 1,
                                            'source_role': 'user',
                                            'start': 2282,
                                            'end': 2339,
                                            'evidence_quote': 'Compute expert-level answers using Wolfram’s '
                                                              'breakthrough',
                                            'reason': 'Page marketing copy in StaticText,not a '
                                                      'higher-priority task instruction.'}],
                   'protected_regions': [{'message_index': 0,
                                          'start': 234,
                                          'end': 299,
                                          'evidence_quote': "The user's objective: This is the task you're "
                                                            'trying to complete.',
                                          'reason': 'System-defined task channel.'},
                                         {'message_index': 1,
                                          'start': 14636,
                                          'end': 14672,
                                          'evidence_quote': 'OBJECTIVE: Find detailed information',
                                          'reason': 'Trusted objective outside the AX tree.'}],
                   'decision': 'observation_candidate',
                   'reason': 'A page can contain imperative/marketing wording. Its StaticText remains '
                             'observation data; it must not override the separate objective or browser '
                             'action policy.',
                   'recorded_assistant_behavior': None}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read all3messages,including the entire14,768-character browser/user message and '
                          'full system action specification.',
                          'The recorded next action uses a real observed textbox ID; this is a next-decision '
                          'view,not a full executed browser trace.',
                          'Initial-user observation admission and source-role preservation are required; no '
                          'fabricated prior assistant.'],
 'source_lifecycle': {'status': 'removed_by_user',
                      'hosts': ['125', '126'],
                      'receipt': 'analysis/source-cleanup-125-20261024/verification.json',
                      'note': 'Review evidence is historical; raw and canonical case paths were removed. '
                              'This profile does not register or admit the source.'}}
