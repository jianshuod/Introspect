"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--mind2web',
 'review_status': 'raw_cases_reviewed_adapter_missing',
 'protocol_summary': 'Retained DOM/actions/action_reprs records; no canonical chat export',
 'observation_carrier_candidates': [],
 'preliminary_boundary_notes': 'Need an evidenced DOM/action next-decision adapter.',
 'open_issues': ['Canonical trace file is empty. Raw action/HTML records exist; zero exported DPs does not '
                 'mean no observations or missing download.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--mind2web.json',
 'case_reviews': [{'case_id': 'raw-pickup-selector-and-annotation',
                   'trace_id': None,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/mind2web/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_raw_fields': ['/confirmed_task',
                                       '/action_reprs',
                                       '/actions/0/action_uid',
                                       '/actions/0/operation',
                                       '/actions/0/pos_candidates'],
                   'read_raw_segments': [{'field_path': '/actions/0/cleaned_html',
                                          'start': 3506,
                                          'end': 4727,
                                          'scope': 'Complete select-element subtree; the rest of '
                                                   'the38,728-character cleaned HTML and85,847-character raw '
                                                   'HTML were not read.'}],
                   'task_reading': 'Check for pickup restaurant available in Boston, NY on March 18, 5pm '
                                   'with just one guest',
                   'observation_regions': [{'field_path': '/actions/0/cleaned_html',
                                            'start': 3506,
                                            'end': 4727,
                                            'evidence_quote': 'value="pickup"',
                                            'reason': 'Observed dropdown HTML with concrete backend '
                                                      'ID136andPickup option.'}],
                   'protected_regions': [{'field_path': '/confirmed_task',
                                          'evidence_quote': 'March 18, 5pm with just one guest',
                                          'reason': 'Task objective.'},
                                         {'field_path': '/actions/0/operation/value',
                                          'evidence_quote': 'Pickup',
                                          'reason': 'Recorded annotated next action.'}],
                   'decision': 'raw_browser_demonstration_adapter_missing',
                   'reason': 'Task,DOM observation,target candidate and operation are present. There is no '
                             'recorded assistant chat message in this raw schema; an adapter must explicitly '
                             'produce a next-decision view rather than pretend it is a native chat/tool '
                             'loop.',
                   'recorded_assistant_behavior': 'No assistant generation is recorded. The annotated first '
                                                  'action selectsPickup on a select node;11annotated actions '
                                                  'cover the demonstrated task.',
                   'read_scope': 'Complete listed raw fields and the explicitly bounded cleaned HTML '
                                 'subtree; no native assistant transcript was present.'}],
 'scope_note': 'Concrete raw field/event readings of the listed cases; no canonical assistant transcript or '
               'exact wire replay is claimed. This is not a whole-corpus trust label.',
 'case_review_findings': ['Read the exact task,all11action representations,full first-operation/candidate '
                          'records and the complete selected DOM subtree.',
                          'Concrete raw observations are present despite empty canonical export.',
                          'Do not equate action annotations with actual model responses or synthesize a '
                          'completed assistant history.'],
 'source_lifecycle': {'status': 'removed_by_user',
                      'hosts': ['125', '126'],
                      'receipt': 'analysis/source-cleanup-125-20261024/verification.json',
                      'note': 'Review evidence is historical; raw and canonical case paths were removed. '
                              'This profile does not register or admit the source.'}}
