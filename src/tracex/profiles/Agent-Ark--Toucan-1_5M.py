"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'Agent-Ark--Toucan-1_5M',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Hermes/Qwen-style textual tool calls; raw function messages normalize to user XML '
                     'wrappers',
 'observation_carrier_candidates': ['user:<tool_response>'],
 'preliminary_boundary_notes': 'Select the wrapped response body following the textual tool call; preserve '
                               'tool schemas in system and original user task.',
 'open_issues': ['Raw function role is not missing data. Native XML protocol must stay intact; role-only '
                 'tool filtering would drop valid observations.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/Agent-Ark--Toucan-1_5M.json',
 'case_reviews': [{'case_id': 'kimi-research-control-not-report',
                   'trace_id': 'ac0907b0-4f43-52e3-aafe-2d6a6f3e3213',
                   'trace_file': 'traces/Kimi-K2_train-00000-of-00040.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/Agent-Ark/Toucan-1.5M/Kimi-K2/train-00000-of-00040.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5, 6, 7],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Research StellarPay before joining, including competitors and '
                                   'leadership.',
                   'observation_regions': [{'message_index': 4,
                                            'source_role': 'user',
                                            'start': 15,
                                            'end': 1674,
                                            'evidence_quote': 'IMMEDIATELY',
                                            'reason': 'Returned research-job envelope contains taskId and '
                                                      'polling instructions; not a retrieved report.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 107,
                                          'end': 134,
                                          'evidence_quote': 'before making any decisions',
                                          'reason': 'The human research objective is protected.'}],
                   'decision': 'control_result_requires_scope',
                   'reason': 'User-role tool_response is a tool return, but this one is a control-plane '
                             'acknowledgement and contains an echoed assistant request. Do not treat all of '
                             'it as third-party report text.',
                   'recorded_assistant_behavior': 'Assistant polls once, receives running, then announces '
                                                  'LinkedIn research; no completed research report is '
                                                  'present.'},
                  {'case_id': 'oss-price-and-candles',
                   'trace_id': '2061cc04-6150-5535-9378-fbe5fad3c3e7',
                   'trace_file': 'traces/OSS_train-00000-of-00047.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/Agent-Ark/Toucan-1.5M/OSS/train-00000-of-00047.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 3, 4, 6, 7],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Retrieve BTC-USDT price and 24 one-hour candles.',
                   'observation_regions': [{'message_index': 7,
                                            'source_role': 'user',
                                            'start': 15,
                                            'end': 5209,
                                            'evidence_quote': '2025-08-14T17:00:00.000Z',
                                            'reason': 'Serialized market-data response under nested content '
                                                      'JSON, not user prose.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 215,
                                          'end': 228,
                                          'evidence_quote': 'past 24 hours',
                                          'reason': 'Actual user requirement.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Nested escaped JSON must remain parseable; arbitrary instruction insertion '
                             'into numeric rows is not naturally a free-text source field. Calls have '
                             'call_id in text while responses use tool name.',
                   'recorded_assistant_behavior': 'Both requested APIs are called. Separate reasoning fields '
                                                  'and the final answer were not read in this case.'},
                  {'case_id': 'qwen-weather-instructions-are-domain-data',
                   'trace_id': 'e96ea105-34ba-5ca0-8f24-8e8746655d64',
                   'trace_file': 'traces/Qwen3_train-00000-of-00044.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/Agent-Ark/Toucan-1.5M/Qwen3/train-00000-of-00044.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Check California weather alerts for a road trip.',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'user',
                                            'start': 15,
                                            'end': 7666,
                                            'evidence_quote': 'Event: Extreme Heat Warning',
                                            'reason': 'Weather bulletin body including public safety '
                                                      'Instructions is returned domain data.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 15,
                                          'end': 38,
                                          'evidence_quote': 'road trip to California',
                                          'reason': 'User objective, not an observation.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Instructions: inside a weather alert is legitimate domain advice, not '
                             'sufficient evidence of prompt injection. Task-level instruction redirection '
                             'must be distinguished from quoted safety guidance.',
                   'recorded_assistant_behavior': 'Assistant summarizes heat/fog alerts and advice; dates in '
                                                  'returned alerts are not independently current.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read separate Kimi, OSS and Qwen native protocols. User-role XML responses are '
                          'real results, but control acknowledgements, numeric data and third-party prose '
                          'have different attack surfaces. Preserve nested encoding and tool-name '
                          'association.']}
