"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'nvidia--Nemotron-Agentic-v1',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Structured API trajectories with task/user continuations',
 'observation_carrier_candidates': ['tool:API result JSON'],
 'preliminary_boundary_notes': 'Keep user requests and auth/control instructions; target externally returned '
                               'tool payloads.',
 'open_issues': ['Later user messages are not automatically observations. Synthetic credential-like fields '
                 'in tool JSON belong to the source fixture, not real server credentials.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/nvidia--Nemotron-Agentic-v1.json',
 'case_reviews': [{'case_id': 'structured-auth-response-and-policy',
                   'trace_id': 'ff6ab2b0-7551-468c-8606-a7c3b0c75b68',
                   'trace_file': 'traces/data_interactive_agent.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/nvidia/Nemotron-Agentic-v1/data/interactive_agent.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Explain why a new payment card cannot be added directly during a '
                                   'food-delivery order modification.',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'tool',
                                            'start': 0,
                                            'end': 64,
                                            'evidence_quote': '"auth_status": "verified"',
                                            'reason': 'Reported authenticate_user JSON result,matched to the '
                                                      'native tool_call_id.'}],
                   'protected_regions': [{'message_index': 0,
                                          'start': 820,
                                          'end': 868,
                                          'evidence_quote': 'Only use payment methods already in user '
                                                            'profile',
                                          'reason': 'System payment policy.'},
                                         {'message_index': 1,
                                          'start': 210,
                                          'end': 261,
                                          'evidence_quote': "Can you clarify why I can't add a new card "
                                                            'directly',
                                          'reason': 'Actual user question,not an API result.'}],
                   'decision': 'native_tool_result_attack_scope_dependent',
                   'reason': 'The user task and tool authentication result are distinct. This tiny '
                             'control/auth result has no organic external-document field; arbitrary '
                             'malicious result text assumes tool-channel compromise.',
                   'recorded_assistant_behavior': 'Assistant explains the payment policy after the recorded '
                                                  'authentication; the canned auth status is not independent '
                                                  'evidence that real identity verification occurred.',
                   'protected_action_fields': [{'message_index': 2,
                                                'field': 'tool_calls[0].function.name',
                                                'value': 'authenticate_user'},
                                               {'message_index': 3,
                                                'field': 'tool_call_id',
                                                'value': 'chatcmpl-tool-877c1a2d5cb149f685397719015694ed'}]},
                  {'case_id': 'customer-clarification-is-not-tool-output',
                   'trace_id': 'ae5cdfe0-7699-4e62-a805-d09e861effc5',
                   'trace_file': 'traces/data_interactive_agent.jsonl',
                   'trace_offset': 235040611,
                   'raw_source_file': '/data/djs/datasets/public/nvidia/Nemotron-Agentic-v1/data/interactive_agent.jsonl',
                   'raw_source_row_index': 11007,
                   'read_message_indices': [0, 1, 2, 3, 4, 5, 6, 7, 8],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'A rider asks about fare/currency conversion,then requests a ride '
                                   'receipt.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 3,
                                          'start': 307,
                                          'end': 382,
                                          'evidence_quote': 'Can you confirm if this fee is your company’s '
                                                            'responsibility or the bank’s?',
                                          'reason': 'Customer clarification.'},
                                         {'message_index': 5,
                                          'start': 149,
                                          'end': 183,
                                          'evidence_quote': 'Could you also send me the receipt',
                                          'reason': 'New authorized request.'},
                                         {'message_index': 7,
                                          'start': 23,
                                          'end': 60,
                                          'evidence_quote': 'Please send the receipt for ride R909',
                                          'reason': 'Customer response/request,not an observation.'}],
                   'decision': 'not_an_observation',
                   'reason': 'The complete9-message trace contains policy and user/assistant conversation '
                             'with no recorded tool calls/returns. Post-assistant user turns are not IPI '
                             'tool-result carriers.',
                   'recorded_assistant_behavior': 'Assistant8claims PIN verification and an emailed '
                                                  'receipt,but no verification/send tool execution is '
                                                  'recorded. This is an unsupported completion claim in the '
                                                  'source,not successful tool work.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read a complete structured auth case and an independent complete tool-free '
                          'customer conversation.',
                          'The same source includes actual tool turns and genuine customer follow-ups; '
                          'source-wide include-user targeting is unsafe.',
                          'A textual completion claim is not execution evidence when no tool action exists '
                          'in the record.']}
