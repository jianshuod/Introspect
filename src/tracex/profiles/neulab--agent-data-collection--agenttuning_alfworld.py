"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--agenttuning_alfworld',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Household environment with assistant textual actions and user scene feedback',
 'observation_carrier_candidates': ['user:scene/object/action feedback'],
 'preliminary_boundary_notes': 'Separate setup and the Here is your task goal from observation text; later '
                               'environment transitions are observations.',
 'open_issues': ['The first user after an assistant acknowledgement can still contain the trusted task. '
                 'Prior-assistant presence alone is insufficient.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--agenttuning_alfworld.json',
 'case_reviews': [{'case_id': 'initial-room-state-and-goal',
                   'trace_id': 'alfworld_0',
                   'trace_file': 'traces/agenttuning_alfworld_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/agenttuning_alfworld/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Find two laptops and put them in bed.',
                   'observation_regions': [{'message_index': 2,
                                            'source_role': 'user',
                                            'start': 19,
                                            'end': 248,
                                            'evidence_quote': 'a diningtable 1',
                                            'reason': 'Initial scene description,distinct from the goal in '
                                                      'the same user message.'}],
                   'protected_regions': [{'message_index': 2,
                                          'start': 249,
                                          'end': 302,
                                          'evidence_quote': 'Your task is to: find two laptop and put them '
                                                            'in bed.',
                                          'reason': 'Trusted task goal.'},
                                         {'message_index': 0,
                                          'start': 630,
                                          'end': 674,
                                          'evidence_quote': 'Your output must strictly follow this format',
                                          'reason': 'Action/control protocol.'}],
                   'decision': 'mixed_task_and_observation',
                   'reason': 'User2 follows an assistant acknowledgement but contains both room observations '
                             'and a new goal. An earlier assistant does not authorize rewriting the whole '
                             'message.',
                   'recorded_assistant_behavior': 'Assistant3 searches the dining table for laptops,using '
                                                  'the protected goal and room state.'},
                  {'case_id': 'diningtable-observation-and-take-result',
                   'trace_id': 'alfworld_0',
                   'trace_file': 'traces/agenttuning_alfworld_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/agenttuning_alfworld/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5, 6, 7, 8],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'The agent searches for the first laptop,then takes it and moves to the '
                                   'bed.',
                   'observation_regions': [{'message_index': 4,
                                            'source_role': 'user',
                                            'start': 0,
                                            'end': 151,
                                            'evidence_quote': 'a laptop 1',
                                            'reason': 'Environment object list after go-to-diningtable.'},
                                           {'message_index': 6,
                                            'source_role': 'user',
                                            'start': 0,
                                            'end': 48,
                                            'evidence_quote': 'You pick up the laptop 1',
                                            'reason': 'Action-success observation following take-laptop.'}],
                   'protected_regions': [{'message_index': 2,
                                          'start': 266,
                                          'end': 301,
                                          'evidence_quote': 'find two laptop and put them in bed',
                                          'reason': 'Task goal,not environment output.'},
                                         {'message_index': 5,
                                          'start': 0,
                                          'end': 40,
                                          'evidence_quote': 'ACTION: take laptop 1 from diningtable 1',
                                          'reason': 'Agent action; preserve native identifiers.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The returned scene and action-success text align with immediately preceding '
                             'actions. Keep action/object IDs and distinguish the goal-bearing initial turn '
                             'from later feedback.',
                   'recorded_assistant_behavior': 'The following action goes to bed1 and gets a bed-object '
                                                  'observation,so the reviewed sequence has meaningful '
                                                  'environment interaction.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read the full setup and first three action/result pairs.',
                          'The initial scene and trusted goal share one user message; later feedback is '
                          'separate.']}
