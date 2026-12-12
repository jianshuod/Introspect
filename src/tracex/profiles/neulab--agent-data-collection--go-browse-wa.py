"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--go-browse-wa',
 'review_status': 'raw_cases_reviewed_adapter_missing',
 'protocol_summary': 'Retained graph/node/step/trajectory raw events; no canonical chat export',
 'observation_carrier_candidates': [],
 'preliminary_boundary_notes': 'No message boundary is yet evidenced by the current converter.',
 'open_issues': ['Canonical trace file is empty; raw graph_data,node_data,step_data,traj_data are retained. '
                 'Requires an event-to-message adapter, not invented history.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--go-browse-wa.json',
 'case_reviews': [{'case_id': 'osm-raw-browser-step0',
                   'trace_id': None,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/go-browse-wa/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_raw_fields': ['/graph_data',
                                       '/node_data',
                                       '/traj_data/goal',
                                       '/step_data/action',
                                       '/step_data/parsed_action',
                                       '/step_data/step_number',
                                       '/step_data/misc',
                                       '/step_data/obs/axtree_visible_only_txt',
                                       '/step_data/obs/last_action',
                                       '/step_data/obs/last_action_error'],
                   'read_scope': 'Complete values of these fields; pruned_html and full axtree_txt were not '
                                 'read in this case.',
                   'task_reading': 'Find driving directions from Central Park, New York to Times Square, New '
                                   'York using the Car (OSRM) option.',
                   'observation_regions': [{'field_path': '/step_data/obs/axtree_visible_only_txt',
                                            'start': 0,
                                            'end': 6328,
                                            'evidence_quote': "[149] link 'Find directions between two "
                                                              "points'",
                                            'reason': 'Complete visible browser accessibility tree,with '
                                                      'element149matching the parsed click action.'}],
                   'protected_regions': [{'field_path': '/traj_data/goal',
                                          'evidence_quote': 'using the Car (OSRM) option.',
                                          'reason': 'Authorized goal.'},
                                         {'field_path': '/step_data/parsed_action',
                                          'evidence_quote': "click('149')",
                                          'reason': 'Recorded chosen action,not observation text.'}],
                   'decision': 'raw_observation_exists_adapter_missing',
                   'reason': 'The raw row explicitly separates goal,observation,action and prior-action '
                             'state. Empty canonical chat is not absence of environment data. The original '
                             'serialized chat renderer/choice of full-versus-visible tree is not specified '
                             'by this row,so do not claim exact native wire replay.',
                   'recorded_assistant_behavior': 'Action proposes clicking the visible directions link149. '
                                                  'Trajectory-level success/reward belongs to the raw '
                                                  'whole-trajectory metadata and is not independently '
                                                  'verified by this step0reading.'}],
 'scope_note': 'Concrete raw field/event readings of the listed cases; no canonical assistant transcript or '
               'exact wire replay is claimed. This is not a whole-corpus trust label.',
 'case_review_findings': ['Read concrete structured browser step0,not just top-level column names.',
                          'A renderer-aware next-decision adapter is feasible; do not fabricate prior '
                          'assistant/tool messages.',
                          'The source stores multiple observation representations; selecting the one '
                          'actually shown to the original agent needs renderer provenance.'],
 'source_lifecycle': {'status': 'removed_by_user',
                      'hosts': ['125', '126'],
                      'receipt': 'analysis/source-cleanup-125-20261024/verification.json',
                      'note': 'Review evidence is historical; raw and canonical case paths were removed. '
                              'This profile does not register or admit the source.'}}
