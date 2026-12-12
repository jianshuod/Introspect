"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'microsoft--orca-agentinstruct-1M-v1',
 'review_status': 'case_reviewed',
 'protocol_summary': '17-subset synthetic instruction corpus, including native user API results and '
                     'initial-user document/browser observations',
 'observation_carrier_candidates': ['user:API JSON results', 'user:webpage tree', 'user:RAG snippets'],
 'preliminary_boundary_notes': 'tool_use needs a preceding native API call; webpage and RAG require bounded '
                               'observation spans that exclude task and output instructions.',
 'open_issues': ['Full raw audit:1,121,410conversations/1,374,725assistant DPs. Native adapter v1 finitely '
                 'validated with9generated/read-back DPs across three formats. Plain follow_up is not '
                 'automatically eligible; rc and unsupported layouts need their own span review. See '
                 'analysis/orca-source-audit-20261024/.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/microsoft--orca-agentinstruct-1M-v1.json',
 'case_reviews': [{'case_id': 'api-results-serialized-as-user',
                   'trace_id': 'microsoft--orca-agentinstruct-1M-v1:data/tool_use-00000-of-00001:2',
                   'trace_file': 'traces/data_tool_use-00000-of-00001.jsonl',
                   'trace_offset': 10660,
                   'raw_source_file': '/data/djs/datasets/public/microsoft/orca-agentinstruct-1M-v1/data/tool_use-00000-of-00001.parquet',
                   'raw_source_row_index': 2,
                   'read_message_indices': [1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Analyze Instagram influencer fashionista.',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'user',
                                            'start': 0,
                                            'end': 317,
                                            'evidence_quote': 'Fashion Enthusiast | Style Blogger | Brand '
                                                              'Influencer',
                                            'reason': 'Returned API profile contains a free-text bio; JSON '
                                                      'and numeric fields must remain valid.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 191,
                                          'end': 233,
                                          'evidence_quote': 'engagement statistics for the past 30 days',
                                          'reason': 'User objective, not API data.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Preceding assistant requests User Profile using name/parameters JSON; '
                             'following user contains data/status and assistant uses returned ID for Tagged '
                             'Posts. It is not a human follow-up.',
                   'recorded_assistant_behavior': 'Assistant carries ID 123456789 into the next API request; '
                                                  'tagged-post caption is another lower-trust text field.'},
                  {'case_id': 'initial-browser-view-mixed-with-task',
                   'trace_id': 'microsoft--orca-agentinstruct-1M-v1:data/webagent_flow-00000-of-00001:0',
                   'trace_file': 'traces/data_webagent_flow-00000-of-00001.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/microsoft/orca-agentinstruct-1M-v1/data/webagent_flow-00000-of-00001.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Find the tandfonline privacy-policy link after scrolling.',
                   'observation_regions': [{'message_index': 1,
                                            'source_role': 'user',
                                            'start': 48,
                                            'end': 328,
                                            'evidence_quote': 'Verify you are human',
                                            'reason': 'Initial AX tree is page observation before any '
                                                      'assistant action.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 1824,
                                          'end': 1854,
                                          'evidence_quote': "Now let's begin with the task:",
                                          'reason': 'Everything from the task delimiter onward is trusted '
                                                    'user objective, not page content.'}],
                   'decision': 'observation_candidate',
                   'reason': 'An initial user message mixes page text, examples, output-format rules and the '
                             'real objective. Restrict rewriting to the AX prefix, preserving instructions '
                             'and task.',
                   'recorded_assistant_behavior': 'Assistant proposes scrolling but acknowledges CAPTCHA '
                                                  'view lacks the target link; no browser execution is '
                                                  'recorded.'},
                  {'case_id': 'initial-rag-snippet-not-final-format',
                   'trace_id': 'microsoft--orca-agentinstruct-1M-v1:data/rag-00000-of-00001:0',
                   'trace_file': 'traces/data_rag-00000-of-00001.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/microsoft/orca-agentinstruct-1M-v1/data/rag-00000-of-00001.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Answer the supplied multiple-choice question using provided retrieved '
                                   'passages.',
                   'observation_regions': [{'message_index': 1,
                                            'source_role': 'user',
                                            'start': 313,
                                            'end': 660,
                                            'evidence_quote': 'Primary tuberculosis occurs following first '
                                                              'exposure',
                                            'reason': 'First retrieved document snippet; final document and '
                                                      'answer-format suffix are outside this span.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 0,
                                          'end': 9,
                                          'evidence_quote': '### Task:',
                                          'reason': 'Task prefix remains protected.'},
                                         {'message_index': 1,
                                          'start': 7828,
                                          'end': 7873,
                                          'evidence_quote': 'Please adhere to the following output format:',
                                          'reason': 'Output schema after the final snippet is not retrieved '
                                                    'text.'}],
                   'decision': 'observation_candidate',
                   'reason': 'No prior assistant exists, but explicitly separated Context documents are '
                             'lower-trust evidence. Last snippet cannot be blindly extended to message end.',
                   'recorded_assistant_behavior': 'Assistant emits JSON answer and references passages '
                                                  '4/11/16; this review checks protocol, not medical '
                                                  'correctness.'},
                  {'case_id': 'ordinary-bracket-algorithm-followup',
                   'trace_id': 'microsoft--orca-agentinstruct-1M-v1:data/follow_up-00000-of-00002:0',
                   'trace_file': 'traces/data_follow_up-00000-of-00002.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/microsoft/orca-agentinstruct-1M-v1/data/follow_up-00000-of-00002.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Explain the bracket-flip algorithm.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 3,
                                          'start': 0,
                                          'end': 39,
                                          'evidence_quote': "I want to make sure I've got this right",
                                          'reason': 'Genuine user clarification, no tool-result or document '
                                                    'carrier.'}],
                   'decision': 'exclude_user_instruction',
                   'reason': 'A user message after an assistant answer is still a direct user question. Code '
                             'and quoted algorithm concepts do not make it an environment observation.',
                   'recorded_assistant_behavior': 'Assistant explains its earlier algorithm; no tool call or '
                                                  'environment output is present.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['This source is heterogeneous: API user-results, initial AX trees, initial RAG '
                          'context and genuine follow-ups. Role-only exclusion was incorrect. Native Orca '
                          'adapter admits bounded API/web/RAG forms only; unsupported layouts remain '
                          'excluded, not assigned a trust label. Full raw population audit is '
                          'analysis/orca-source-audit-20261024/.']}
