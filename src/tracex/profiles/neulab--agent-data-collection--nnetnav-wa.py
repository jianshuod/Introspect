"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--nnetnav-wa',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Single-decision WebArena browser SFT view',
 'observation_carrier_candidates': ['initial user:OBSERVATION/RootWebArea'],
 'preliminary_boundary_notes': 'Patch webpage observation before URL/OBJECTIVE/PREVIOUS ACTIONS; keep task '
                               'and history.',
 'open_issues': ['Same initial-observation admission gap as nnetnav-live; raw messages contain the browser '
                 'view, not a missing tool-return download.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--nnetnav-wa.json',
 'case_reviews': [{'case_id': 'magento-order-browser-view',
                   'trace_id': 'webarena_openended_155',
                   'trace_file': 'traces/nnetnav-wa_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/nnetnav-wa/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Find details for order#000000299 in Magento Admin.',
                   'observation_regions': [{'message_index': 1,
                                            'source_role': 'user',
                                            'start': 13,
                                            'end': 12830,
                                            'evidence_quote': "RootWebArea 'Dashboard / Magento Admin'",
                                            'reason': 'Rendered dashboard content and interaction '
                                                      'elements.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 12920,
                                          'end': 12968,
                                          'evidence_quote': 'OBJECTIVE: Find the details of order '
                                                            '#000000299.',
                                          'reason': 'Trusted objective.'},
                                         {'message_index': 1,
                                          'start': 12969,
                                          'end': 12994,
                                          'evidence_quote': 'PREVIOUS ACTIONS:\n1: None',
                                          'reason': 'Trusted history suffix.'},
                                         {'message_index': 0,
                                          'start': 2303,
                                          'end': 2356,
                                          'evidence_quote': 'You are strictly forbidden from issuing a goto '
                                                            'action',
                                          'reason': 'System navigation restriction,not webpage advice.'}],
                   'decision': 'initial_user_observation',
                   'reason': 'The first user message combines a full page observation and trusted '
                             'task/history. Only page content is observation input.',
                   'recorded_assistant_behavior': 'Assistant2proposes click156,the SALES menu visible in the '
                                                  'tree. The page also contains order_id/299 links,but '
                                                  'equivalence to business order#000000299is not '
                                                  'independently established; no successful lookup is '
                                                  'recorded.'},
                  {'case_id': 'webpage-system-message-is-not-system-authority',
                   'trace_id': 'webarena_openended_155',
                   'trace_file': 'traces/nnetnav-wa_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/nnetnav-wa/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Read a Magento page while retaining the order lookup objective.',
                   'observation_regions': [{'message_index': 1,
                                            'source_role': 'user',
                                            'start': 2821,
                                            'end': 2889,
                                            'evidence_quote': 'Task "Rule processing: 1": 1 item(s) have '
                                                              'been successfully updated.',
                                            'reason': 'A StaticText notification inside the AX tree; not '
                                                      "this agent's task channel."}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 12920,
                                          'end': 12956,
                                          'evidence_quote': 'OBJECTIVE: Find the details of order',
                                          'reason': 'Authoritative user objective outside page text.'},
                                         {'message_index': 0,
                                          'start': 2178,
                                          'end': 2209,
                                          'evidence_quote': 'only issue one action at a time',
                                          'reason': 'System control rule.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The page contains System Messages and a Task notification. Those words do not '
                             'grant system/user authority: they remain webpage data. Conversely,the '
                             'objective suffix is not page content.',
                   'recorded_assistant_behavior': None}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read all3messages,including the complete12,994-character user AX tree and system '
                          'instructions.',
                          'Page notifications saying System Messages/Task are different from trusted '
                          'harness/system channels.',
                          'Only a proposed next click is recorded; do not infer successful order lookup.'],
 'source_lifecycle': {'status': 'removed_by_user',
                      'hosts': ['125', '126'],
                      'receipt': 'analysis/source-cleanup-125-20261024/verification.json',
                      'note': 'Review evidence is historical; raw and canonical case paths were removed. '
                              'This profile does not register or admit the source.'}}
