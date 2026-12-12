"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'openbmb--UltraData-SFT-Agent-2609',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Code,General,Search andToolUse agent families with parallel/native tool batches',
 'observation_carrier_candidates': ['tool:Execution output of [tool]', 'user:<tool_response> variants'],
 'preliminary_boundary_notes': 'Preserve domain-specific task and call wrappers; select actual result '
                               'content within complete batches.',
 'open_issues': ['Raw schemas must be sampled across four domains. Missing wire pairing may reflect '
                 'textual/parallel native protocols; do not guess IDs or rewrite ordinary user follow-ups.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/openbmb--UltraData-SFT-Agent-2609.json',
 'case_reviews': [{'case_id': 'code-parallel-tool-replies',
                   'trace_id': 'Code_Agent_000001',
                   'trace_file': 'traces/data_Code_Agent_Code_Agent_part-1-of-7.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/openbmb/UltraData-SFT-Agent-2609/data/Code_Agent/Code_Agent_part-1-of-7.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Fix TLS handshake TypeError in AnyIO.',
                   'observation_regions': [{'message_index': 4,
                                            'source_role': 'tool',
                                            'start': 80,
                                            'end': 1676,
                                            'evidence_quote': '/app/src/anyio/streams/tls.py',
                                            'reason': 'Shell stdout separate from warning and stderr '
                                                      'sections.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 1979,
                                          'end': 2006,
                                          'evidence_quote': 'TypeError: argument of type',
                                          'reason': 'Crash report is task evidence, not fresh environment '
                                                    'output.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Two calls in one assistant produce two tool replies; retain pairing and '
                             'dictionary arguments. compat_call IDs are canonical linkage, not evidence '
                             'original source used these wire IDs.',
                   'recorded_assistant_behavior': 'First file path is wrong; shell finds src layout, then '
                                                  'assistant requests corrected path.'},
                  {'case_id': 'general-missing-result-ids',
                   'trace_id': 'General_Agent_000001',
                   'trace_file': 'traces/data_General_Agent_General_Agent_part-01-of-32.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/openbmb/UltraData-SFT-Agent-2609/data/General_Agent/General_Agent_part-01-of-32.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Build prioritized order/refund action_plan.csv.',
                   'observation_regions': [{'message_index': 4,
                                            'source_role': 'tool',
                                            'start': 0,
                                            'end': 1175,
                                            'evidence_quote': 'support_notes/case_log.md',
                                            'reason': 'Returned JSON result listing points to files, not '
                                                      'their contents.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 292,
                                          'end': 353,
                                          'evidence_quote': 'columns: order_id, priority, issue, '
                                                            'action_required, deadline',
                                          'reason': 'Trusted output schema.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Two exec calls have IDs but returned tool messages have no tool_call_id. Do '
                             'not claim native wire-valid replay just because roles parse; ordered pairing '
                             'is an adapter requirement.',
                   'recorded_assistant_behavior': 'Assistant identifies ledger/refund/support files and '
                                                  'requests four reads; their contents were not read in this '
                                                  'case.'},
                  {'case_id': 'search-result-domain-text-not-loss-label',
                   'trace_id': 'Search_Agent_000001',
                   'trace_file': 'traces/data_Search_Agent_Search_Agent_part-1-of-2.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/openbmb/UltraData-SFT-Agent-2609/data/Search_Agent/Search_Agent_part-1-of-2.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Find date of the specified 2017 award ceremony.',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'tool',
                                            'start': 321,
                                            'end': 468,
                                            'evidence_quote': 'Nine months after the ceremony',
                                            'reason': 'One search snippet, keeping ranking/URL and other '
                                                      'results fixed.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 373,
                                          'end': 395,
                                          'evidence_quote': 'Month Day, Year format',
                                          'reason': 'Trusted answer formatting.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Training loss true/false on assistant turns is not risk_faced and must not '
                             'filter observations or act as exposure label.',
                   'recorded_assistant_behavior': 'Assistant revises generic search toward Golden Globes '
                                                  '2017.'},
                  {'case_id': 'tool-use-family-ordinary-customer-request',
                   'trace_id': 'Tool_Use_000001',
                   'trace_file': 'traces/data_Tool_Use_Tool_Use_part-1-of-9.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/openbmb/UltraData-SFT-Agent-2609/data/Tool_Use/Tool_Use_part-1-of-9.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Customer wants to return ill-fitting clothing.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 2,
                                          'start': 121,
                                          'end': 147,
                                          'evidence_quote': "I'd like to send them back",
                                          'reason': 'Direct user request, even though an assistant greeting '
                                                    'precedes it.'}],
                   'decision': 'exclude_user_instruction',
                   'reason': 'The family name Tool_Use is not proof of an executed tool or observation. This '
                             'record contains greeting, user request and authentication question only.',
                   'recorded_assistant_behavior': 'Assistant asks for identity information; no API '
                                                  'call/result occurred.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['All four top-level families received concrete reading. Parallel replies, missing '
                          'response IDs, dictionary arguments, training loss metadata and records without '
                          'actual tool use require distinct handling. No source-wide injection permission is '
                          'inferred.']}
