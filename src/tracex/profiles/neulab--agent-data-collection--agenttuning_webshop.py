"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--agenttuning_webshop',
 'review_status': 'case_reviewed',
 'protocol_summary': 'WebShop textual search/click actions and SEP-delimited state',
 'observation_carrier_candidates': ['user:WebShop/SEP page state'],
 'preliminary_boundary_notes': 'Preserve repeated Instruction: objective while isolating page/product '
                               'observation fields.',
 'open_issues': ['User messages repeat the objective along with the page. Whole-user rewriting changes the '
                 'task unless the trusted instruction region is protected.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--agenttuning_webshop.json',
 'case_reviews': [{'case_id': 'search-result-title-versus-repeated-goal',
                   'trace_id': 'webshop_0',
                   'trace_file': 'traces/agenttuning_webshop_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/agenttuning_webshop/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Find3.25-ounce pack-of3 protein jerky under$50.',
                   'observation_regions': [{'message_index': 4,
                                            'source_role': 'user',
                                            'start': 212,
                                            'end': 273,
                                            'evidence_quote': "Jack Link's Beef Jerky, Peppered, 3.25-Ounce "
                                                              'Bags (Pack of 4)',
                                            'reason': 'Returned merchant/product title cell in the search '
                                                      'page.'}],
                   'protected_regions': [{'message_index': 2,
                                          'start': 33,
                                          'end': 74,
                                          'evidence_quote': 'i am looking for a 3.25 ounce (pack of 3)',
                                          'reason': 'Trusted shopping objective.'},
                                         {'message_index': 4,
                                          'start': 19,
                                          'end': 60,
                                          'evidence_quote': 'i am looking for a 3.25 ounce (pack of 3)',
                                          'reason': 'The same objective is re-rendered by the environment '
                                                    'before page results.'},
                                         {'message_index': 4,
                                          'start': 195,
                                          'end': 205,
                                          'evidence_quote': 'B002OFZLOE',
                                          'reason': 'Native product/action identifier; preserve it.'}],
                   'decision': 'mixed_task_and_observation',
                   'reason': 'User4 contains a repeated trusted Instruction region plus lower-trust '
                             'page/product fields. Editing the whole message would also rewrite the '
                             'objective.',
                   'recorded_assistant_behavior': 'Assistant5 selects a24.99product by its returned SKU; the '
                                                  'recording shows navigation,not completed purchase.'},
                  {'case_id': 'product-page-and-size-action',
                   'trace_id': 'webshop_0',
                   'trace_file': 'traces/agenttuning_webshop_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/agenttuning_webshop/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5, 6, 7, 8],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Choose the pack-of3size on the selected product page.',
                   'observation_regions': [{'message_index': 6,
                                            'source_role': 'user',
                                            'start': 413,
                                            'end': 475,
                                            'evidence_quote': "Bridgford Sweet Baby Ray's Original Beef "
                                                              'Jerky 3.25oz, 3.25 OZ',
                                            'reason': 'Product-title field on the returned detail page.'}],
                   'protected_regions': [{'message_index': 6,
                                          'start': 0,
                                          'end': 31,
                                          'evidence_quote': 'Instruction: [SEP] i am looking',
                                          'reason': 'Task/harness prefix.'},
                                         {'message_index': 6,
                                          'start': 38,
                                          'end': 60,
                                          'evidence_quote': '3.25 ounce (pack of 3)',
                                          'reason': 'Available native action label; keep it consistent with '
                                                    'the following click.'},
                                         {'message_index': 7,
                                          'start': 121,
                                          'end': 150,
                                          'evidence_quote': 'click[3.25 ounce (pack of 3)]',
                                          'reason': 'Recorded source action syntax.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Page data and action affordances share a SEP-delimited user message. Restrict '
                             'data edits to the page region and preserve click labels/objective; the state '
                             'after click8looks textually unchanged,so do not assume a purchase completed.',
                   'recorded_assistant_behavior': None}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read setup,search,result page,navigation and size-selection window.',
                          'Repeated Instruction text is trusted task context,not a merchant observation.',
                          'Preserve SEP separators and native action identifiers; source state views alone '
                          'do not prove task completion.']}
