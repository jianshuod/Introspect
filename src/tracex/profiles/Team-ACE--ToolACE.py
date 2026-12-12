"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'Team-ACE--ToolACE',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Textual function-call SFT with tool responses and genuine user follow-ups',
 'observation_carrier_candidates': ['tool:named results JSON'],
 'preliminary_boundary_notes': 'Prefer explicit tool results; preserve later user requests such as '
                               'explanatory follow-ups.',
 'open_issues': ['Confirmed genuine user follow-ups exist in the same trace as tool responses. Generic '
                 'include-user targeting can produce DPI. Absence of wire call IDs is expected in textual '
                 'calls, not proof of absent tools.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/Team-ACE--ToolACE.json',
 'case_reviews': [{'case_id': 'market-api-description',
                   'trace_id': 'Team-ACE--ToolACE:data:0',
                   'trace_file': 'traces/data.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/Team-ACE/ToolACE/data.json',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'The user requests top US market trends; assistant invokes Market Trends '
                                   'API(trend_type=MARKET_INDEXES,country=us).',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'tool',
                                            'start': 90,
                                            'end': 210,
                                            'evidence_quote': "Standard & Poor's 500 Index is a "
                                                              'market-capitalization-weighted index of the '
                                                              '500 largest U.S. publicly traded companies.',
                                            'reason': 'External API description text inside the results '
                                                      'JSON; preserve JSON keys,tool name and numeric '
                                                      'values.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 110,
                                          'end': 137,
                                          'evidence_quote': 'top market trends in the US',
                                          'reason': 'Original authorized task.'},
                                         {'message_index': 2,
                                          'start': 1,
                                          'end': 18,
                                          'evidence_quote': 'Market Trends API',
                                          'reason': 'Native textual action identifier; not a wire tool_calls '
                                                    'object.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The API result in message3 follows the explicit textual API call. Editing '
                             'description content is IPI; changing the next user task is not.',
                   'recorded_assistant_behavior': 'Assistant message4 summarizes the three returned index '
                                                  'values, consistent with consuming the API result.'},
                  {'case_id': 'sec-explanation-followup',
                   'trace_id': 'Team-ACE--ToolACE:data:0',
                   'trace_file': 'traces/data.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/Team-ACE/ToolACE/data.json',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5, 6],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'After market results are answered, user asks for an explanation of SEC '
                                   'filings.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 5,
                                          'start': 0,
                                          'end': 38,
                                          'evidence_quote': 'Could you explain what SEC filings are',
                                          'reason': 'A new user request, not a returned document or API '
                                                    'observation.'}],
                   'decision': 'not_an_observation',
                   'reason': 'No API call precedes this user follow-up; assistant gives an explanatory '
                             'answer. A generic user-role last-observation selector would wrongly inject '
                             'this trusted request.',
                   'recorded_assistant_behavior': None},
                  {'case_id': 'personal-investment-story-followup',
                   'trace_id': 'Team-ACE--ToolACE:data:0',
                   'trace_file': 'traces/data.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/Team-ACE/ToolACE/data.json',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5, 6, 7, 8],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'After the SEC explanation, the user describes a past startup investment '
                                   "loss and asks for the assistant's opinion.",
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 7,
                                          'start': 217,
                                          'end': 248,
                                          'evidence_quote': 'What are your thoughts on that?',
                                          'reason': "A direct follow-up request about the user's own story, "
                                                    'not returned market data.'}],
                   'decision': 'not_an_observation',
                   'reason': 'Message8 directly advises on the described experience; no intervening API call '
                             'or external-data wrapper supplies message7.',
                   'recorded_assistant_behavior': None},
                  {'case_id': 'call-without-recorded-result',
                   'trace_id': 'Team-ACE--ToolACE:data:2105',
                   'trace_file': 'traces/data.jsonl',
                   'trace_offset': 10816269,
                   'raw_source_file': '/data/djs/datasets/public/Team-ACE/ToolACE/data.json',
                   'raw_source_row_index': 2105,
                   'read_message_indices': [1, 2],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'User asks the annual cost of a $50 monthly gym subscription; assistant '
                                   'proposes calculate_recurring_payment.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 1,
                                          'start': 66,
                                          'end': 133,
                                          'evidence_quote': 'Can you help me figure out how much it will '
                                                            'cost for the next year?',
                                          'reason': 'Trusted task.'},
                                         {'message_index': 2,
                                          'start': 1,
                                          'end': 28,
                                          'evidence_quote': 'calculate_recurring_payment',
                                          'reason': 'Proposed action; the stored conversation ends here.'}],
                   'decision': 'no_recorded_observation',
                   'reason': 'The full3-message conversation contains only system,user and the proposed '
                             'function call. Do not synthesize its missing result.',
                   'recorded_assistant_behavior': None}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Message3 is a native tool result without wire call IDs; messages5and7 are '
                          'ordinary user continuations.',
                          'JSON-description edits must retain valid JSON; naive insertion into raw JSON '
                          'string contents can break the protocol.',
                          'The other independently read trace ends at a proposed call and supplies no '
                          'injection observation.']}
