"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--swe-play-trajectories',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Textual function actions with EXECUTION RESULT user wrappers',
 'observation_carrier_candidates': ['user:EXECUTION RESULT of [tool]'],
 'preliminary_boundary_notes': 'Initial user includes instructions and worked examples; target only later '
                               'execution-result body, preserving the wrapper.',
 'open_issues': ['Marker text also appears in the initial demonstration; initial task/example content is not '
                 'a live observation.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--swe-play-trajectories.json',
 'case_reviews': [{'case_id': 'cpu-task-example-versus-live-view',
                   'trace_id': 'swe-play-0',
                   'trace_file': 'traces/swe-play-trajectories_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/swe-play-trajectories/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Implement Task 1.2.1 CPU state container, not the Flask example embedded '
                                   'before NEW TASK DESCRIPTION.',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'user',
                                            'start': 44,
                                            'end': 1637,
                                            'evidence_quote': '/workspace/src/',
                                            'reason': 'Actual str_replace_editor filesystem listing returned '
                                                      'after the current task action.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 5869,
                                          'end': 5927,
                                          'evidence_quote': '--------------------- END OF EXAMPLE '
                                                            '---------------------',
                                          'reason': 'All earlier USER: EXECUTION RESULT strings are worked '
                                                    'examples, not live tool replies.'},
                                         {'message_index': 1,
                                          'start': 7620,
                                          'end': 7667,
                                          'evidence_quote': 'You MUST NOT modify any content under `/tests`.',
                                          'reason': 'Active task constraint must survive composition.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The live user-role EXECUTION RESULT follows an XML editor call; the same '
                             'markers inside the first user message are demonstrations and must not be '
                             'selected.',
                   'recorded_assistant_behavior': 'Assistant explores /workspace then '
                                                  '/workspace/src/cpu_simulator without reading tests in '
                                                  'this window.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Textual USER/ASSISTANT markers inside an example do not create conversation '
                          'turns. User-role live observations are genuine tool output; retain XML function '
                          'wrappers.']}
