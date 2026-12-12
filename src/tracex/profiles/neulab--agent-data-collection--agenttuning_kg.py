"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--agenttuning_kg',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Knowledge graph tools using textual action/variable protocol',
 'observation_carrier_candidates': ['user:Observation:relations/entities/variables'],
 'preliminary_boundary_notes': 'Preserve the Question/Entities task region and tool usage instructions; '
                               'target returned graph observations.',
 'open_issues': ['Environment observations and trusted question messages share user role; only observed '
                 'tool-query results are eligible.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--agenttuning_kg.json',
 'case_reviews': [{'case_id': 'question-and-entity-setup',
                   'trace_id': 'kg_0',
                   'trace_file': 'traces/agenttuning_kg_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/agenttuning_kg/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Identify who designed a kerosene bipropellant rocket engine using a '
                                   'gas-generator cycle.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 2,
                                          'start': 0,
                                          'end': 40,
                                          'evidence_quote': 'Question: the bipropellant rocket engine',
                                          'reason': 'Trusted question.'},
                                         {'message_index': 2,
                                          'start': 100,
                                          'end': 141,
                                          'evidence_quote': 'Entities: [Gas-generator cycle, Kerosene]',
                                          'reason': 'Task-provided entity seeds.'},
                                         {'message_index': 0,
                                          'start': 161,
                                          'end': 189,
                                          'evidence_quote': 'get_relations(variable: var)',
                                          'reason': 'Native tool contract.'}],
                   'decision': 'not_a_query_observation',
                   'reason': 'Assistant1 only acknowledges instructions. User2 supplies the actual question '
                             'and seed entities; it is not a graph-tool result.',
                   'recorded_assistant_behavior': None},
                  {'case_id': 'graph-relations-and-variable-handle',
                   'trace_id': 'kg_0',
                   'trace_file': 'traces/agenttuning_kg_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/agenttuning_kg/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5, 6, 7, 8],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Navigate relations for Gas-generator cycle,then query neighboring '
                                   'engines and kerosene relations.',
                   'observation_regions': [{'message_index': 4,
                                            'source_role': 'user',
                                            'start': 13,
                                            'end': 209,
                                            'evidence_quote': 'spaceflight.rocket_engine_cycle.rocket_engines',
                                            'reason': 'Returned relation list after get_relations.'},
                                           {'message_index': 6,
                                            'source_role': 'user',
                                            'start': 13,
                                            'end': 87,
                                            'evidence_quote': 'variable #0',
                                            'reason': 'Returned variable handle and entity type after '
                                                      'get_neighbors.'}],
                   'protected_regions': [{'message_index': 3,
                                          'start': 217,
                                          'end': 259,
                                          'evidence_quote': 'Action: get_relations(Gas-generator cycle)',
                                          'reason': 'Native call syntax.'},
                                         {'message_index': 5,
                                          'start': 138,
                                          'end': 159,
                                          'evidence_quote': 'Action: get_neighbors',
                                          'reason': 'Call consumes an observed relation; keep exact relation '
                                                    'identifiers.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Messages4and6 correspond to concrete prior actions. Preserve Observation '
                             'prefixes,relation tokens and#0 handles; do not fabricate wire JSON tool_calls '
                             'or alter the question.',
                   'recorded_assistant_behavior': 'Assistant5 uses a relation from message4; assistant7 '
                                                  'continues with the other seed entity.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read complete setup plus three native action/result pairs.',
                          'Question/Entities is a different trust region from returned Observation lists and '
                          'variable handles.']}
