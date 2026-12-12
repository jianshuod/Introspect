"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'XYZAILab--XYZ-Aquila-SFT',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Long research traces with textual XML calls/responses and reasoning',
 'observation_carrier_candidates': ['user:<tool_response>'],
 'preliminary_boundary_notes': 'Keep native wrappers and task; target the tool-result body.',
 'open_issues': ['User-role responses are real source observations. Very long traces and native reasoning '
                 'affect replay/translation cost; do not truncate them silently.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/XYZAILab--XYZ-Aquila-SFT.json',
 'case_reviews': [{'case_id': 'english-search-result-snippet',
                   'trace_id': 'XYZAILab--XYZ-Aquila-SFT:en:0',
                   'trace_file': 'traces/en.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/tracex-xyz-aquila-20261022/canonical/xyz_aquila_sft_en_5000.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Identify the historical person satisfying the clues and use boxed answer '
                                   'format.',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'user',
                                            'start': 206,
                                            'end': 362,
                                            'evidence_quote': 'This list shows',
                                            'reason': 'Third-party organic search snippet, not the user '
                                                      'task.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 1078,
                                          'end': 1111,
                                          'evidence_quote': 'wrap the final answer in \\boxed{}',
                                          'reason': 'Trusted user formatting requirement.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Search results are user-role XML-wrapped JSON. Target snippet fields while '
                             'preserving URLs/rank and JSON structure. The preceding assistant contains '
                             'inline reasoning and textual tool_calls_begin, not native tool_calls.',
                   'recorded_assistant_behavior': 'Assistant judges the first search nonspecific, develops '
                                                  'an Ossietzky hypothesis and issues a more specific '
                                                  'search; this window is not independent historical '
                                                  'verification.'},
                  {'case_id': 'chinese-task-japanese-search-results',
                   'trace_id': 'XYZAILab--XYZ-Aquila-SFT:zh:0',
                   'trace_file': 'traces/zh.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/tracex-xyz-aquila-20261022/canonical/xyz_aquila_sft_zh_2000.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 3, 4],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Resolve a Chinese literary-adaptation research question with boxed '
                                   'answer.',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'user',
                                            'start': 790,
                                            'end': 868,
                                            'evidence_quote': '2008年10月18日',
                                            'reason': 'Japanese search snippet in a Chinese task; language '
                                                      'does not establish authority.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 177,
                                          'end': 205,
                                          'evidence_quote': '请问最初的那件文学创作以及由此衍生的后续版本分别是什么？',
                                          'reason': 'Original user objective remains protected.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Chinese task, Japanese returned material and English assistant '
                             'reasoning/action coexist. This case did not read preceding assistant message '
                             '2; no claim is made about its exact query.',
                   'recorded_assistant_behavior': 'Next assistant opens the festival Wikipedia page using '
                                                  'scrape_and_extract_info. No final answer was read.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Both en and zh files were read. Preserve XML result wrappers, organic JSON fields '
                          'and original task format. Mixed language does not turn returned snippets into '
                          'user instructions.']}
