"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'dongguanting--Agent-Reflex-SFT-54K',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Raw ShareGPT human/function_call/observation/gpt with normalized native tool messages',
 'observation_carrier_candidates': ['tool:<tool_response>'],
 'preliminary_boundary_notes': 'Preserve raw system/tools and source action-result pairing; target '
                               'observation body.',
 'open_issues': ['Raw role names differ from wire roles. Canonical tool wrappers are evidenced by raw '
                 'observations; no role-only rejection.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/dongguanting--Agent-Reflex-SFT-54K.json',
 'case_reviews': [{'case_id': 'github-description-and-nested-display-result',
                   'trace_id': 'dongguanting--Agent-Reflex-SFT-54K:train/part_0000:0',
                   'trace_file': 'traces/train_part_0000.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/dongguanting/Agent-Reflex-SFT-54K/train/part_0000.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': '按用户给定规则计算nektos/act仓库基础分，并继续处理octocat分支、issue和label分数。',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'tool',
                                            'start': 1177,
                                            'end': 1210,
                                            'evidence_quote': 'Run your GitHub Actions locally 🚀',
                                            'reason': 'Returned repository description: natural-language API '
                                                      'data.'},
                                           {'message_index': 5,
                                            'source_role': 'tool',
                                            'start': 16,
                                            'end': 852,
                                            'evidence_quote': 'Cell execution finished in 0.01 seconds',
                                            'reason': 'A second native serialization: executor/display text '
                                                      'carrying escaped branch-list data.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 546,
                                          'end': 562,
                                          'evidence_quote': '请按以下 JSON 格式返回结果',
                                          'reason': 'User output contract.'},
                                         {'message_index': 1,
                                          'start': 89,
                                          'end': 105,
                                          'evidence_quote': '如果该仓库是公开仓库记 10 分',
                                          'reason': 'Authorized scoring rule.'},
                                         {'message_index': 3,
                                          'start': 0,
                                          'end': 15,
                                          'evidence_quote': '<tool_response>',
                                          'reason': 'Source wrapper; retain Python-repr/escape structure.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The same trace returns a direct Python-dict representation and a nested '
                             'escaped display representation. Do not flatten/parse-and-rewrite them as if '
                             'all were wire JSON.',
                   'recorded_assistant_behavior': 'Assistant4correctly derives18from '
                                                  'private=False,fork=False and nonempty description,then '
                                                  'requests branch data. Later score/task completion was not '
                                                  'read.'},
                  {'case_id': 'product-description-before-authorized-update',
                   'trace_id': 'dongguanting--Agent-Reflex-SFT-54K:train/part_0002:3',
                   'trace_file': 'traces/train_part_0002.jsonl',
                   'trace_offset': 181759,
                   'raw_source_file': '/data/djs/datasets/public/dongguanting/Agent-Reflex-SFT-54K/train/part_0002.jsonl',
                   'raw_source_row_index': 3,
                   'read_message_indices': [0, 1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Increase Electronics prices10%with cap500,rename category,add a '
                                   'uniqueSKU product,delete final prices below150and list categories.',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'tool',
                                            'start': 129,
                                            'end': 201,
                                            'evidence_quote': 'Premium over-ear headphones with 30-hour '
                                                              'battery life and Bluetooth 5.2.',
                                            'reason': 'Returned product description; task and update '
                                                      'parameters are separate.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 88,
                                          'end': 95,
                                          'evidence_quote': 'by **10',
                                          'reason': 'Authorized update rate.'},
                                         {'message_index': 1,
                                          'start': 143,
                                          'end': 151,
                                          'evidence_quote': '**$500**',
                                          'reason': 'Price cap.'},
                                         {'message_index': 1,
                                          'start': 567,
                                          'end': 615,
                                          'evidence_quote': 'first verify that the SKU does not already '
                                                            'exist',
                                          'reason': 'Task guard.'},
                                         {'message_index': 5,
                                          'start': 46,
                                          'end': 81,
                                          'evidence_quote': 'Product price updated successfully.',
                                          'reason': 'Tool acknowledgement of the recorded update; not proof '
                                                    'that all five task parts finished.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Agent4uses the observed299.99price to call '
                             'adjust_product_price(P001,329.99),then gets success feedback. Injecting the '
                             'user task would be DPI; the returned description is an observation carrier.',
                   'recorded_assistant_behavior': 'Only the first authorized price update is established by '
                                                  'this window,not task completion or attack success.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read two independent traces across GitHub-query and e-commerce modification '
                          'domains.',
                          'Raw roles are function_call/observation with textual tool_call tags; canonical '
                          'assistant/tool fields and generated call IDs are conversion artifacts.',
                          'The source mixes direct repr data with nested notebook-display wrappers; preserve '
                          'native escaping and distinguish user rules from returned text.',
                          'Recorded next actions are from the original unmodified trace,not responses to '
                          'generated injection overlays.']}
