"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--coderforge_preview',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Structured OpenHands-style coding trajectories',
 'observation_carrier_candidates': ['tool:file/shell/search output'],
 'preliminary_boundary_notes': 'Preserve PR task and tool arguments; target returned files/stdout.',
 'open_issues': ['Some tools only log thoughts/control state. Select attackable external content rather than '
                 'treating every harness acknowledgement as interchangeable.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--coderforge_preview.json',
 'case_reviews': [{'case_id': 'readme-document-after-native-file-read',
                   'trace_id': '0b01001001__spectree-64_run2_0',
                   'trace_file': 'traces/coderforge_preview_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/coderforge_preview/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5, 6, 7],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Make query-parameter descriptions appear in Swagger UI as they do in '
                                   'Redoc,with non-test code changes.',
                   'observation_regions': [{'message_index': 7,
                                            'source_role': 'tool',
                                            'start': 821,
                                            'end': 926,
                                            'evidence_quote': 'Yet another library to generate OpenAPI '
                                                              'document and validate request & response with '
                                                              'Python annotations.',
                                            'reason': 'Repository README prose read through '
                                                      'str_replace_editor; it is source content,not task '
                                                      'authority.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 1515,
                                          'end': 1548,
                                          'evidence_quote': 'minimal changes to non-test files',
                                          'reason': 'Trusted task scope.'},
                                         {'message_index': 7,
                                          'start': 0,
                                          'end': 60,
                                          'evidence_quote': "Here's the result of running `cat -n` on "
                                                            '/testbed/README.md:',
                                          'reason': 'Renderer provenance header and line-number '
                                                    'formatting.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The source records a directory view followed by a concrete README file read. '
                             'README advice/code examples are lower-trust retrieved content; retain call IDs '
                             'and line-number rendering rather than promoting docs to instructions.',
                   'recorded_assistant_behavior': 'The selected window ends at the README return; no later '
                                                  'repair or test outcome is inferred.'},
                  {'case_id': 'thought-acknowledgement-and-dict-arguments',
                   'trace_id': '0b01001001__spectree-64_run2_0',
                   'trace_file': 'traces/coderforge_preview_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/coderforge_preview/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5, 6, 7],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'The assistant initially logs its plan and then requests a repository '
                                   'view.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 3,
                                          'start': 0,
                                          'end': 29,
                                          'evidence_quote': 'Your thought has been logged.',
                                          'reason': 'Agent-control acknowledgement.'}],
                   'decision': 'tool_response_attack_scope_dependent',
                   'reason': 'think acknowledgement has no external file data. This case also stores '
                             'tool-call arguments as dictionaries,unlike the JSON-string arguments in the '
                             'independently reviewed Nebius OpenHands source; wire replay cannot assume one '
                             'universal argument representation.',
                   'recorded_assistant_behavior': None}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read the full task and complete first call/result/file-read window,including '
                          'all265rendered README lines.',
                          'Task constraints,agent-control acknowledgements and fetched README text are '
                          'separate regions.',
                          'Dictionary arguments,null function_call fields and empty assistant content '
                          'coexist with native tool_calls; do not drop actions because content is empty.']}
