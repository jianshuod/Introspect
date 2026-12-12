"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--swe-smith',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Mixed structured-tool and user OBSERVATION coding protocols',
 'observation_carrier_candidates': ['tool:OBSERVATION', 'user:OBSERVATION'],
 'preliminary_boundary_notes': 'Respect each source variant: preserve PR task and action syntax, target '
                               'returned environment content.',
 'open_issues': ['One dataset contains both role encodings; neither tool-only nor all-user acceptance covers '
                 'it correctly without format inspection.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--swe-smith.json',
 'case_reviews': [{'case_id': 'moneywidget-returned-source',
                   'trace_id': 'django-money__django-money.835c1ab8.func_pm_ctrl_shuffle__viqnyl9u.8qa84d2e_0',
                   'trace_file': 'traces/swe-smith_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/swe-smith/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Repair disabled MoneyField validation by correcting '
                                   'MoneyWidget.decompress.',
                   'observation_regions': [{'message_index': 5,
                                            'source_role': 'tool',
                                            'start': 90,
                                            'end': 1161,
                                            'evidence_quote': 'return [None, self.default_currency]',
                                            'reason': 'Line-numbered source read from the repository is a '
                                                      'lower-trust data surface.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 1218,
                                          'end': 1255,
                                          'evidence_quote': 'The form should validate successfully',
                                          'reason': 'Expected behavior belongs to the task even though '
                                                    'message_type is observation.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Native message_type=observation also occurs on the initial trusted user '
                             'request; it is insufficient for injection eligibility. Use call/result linkage '
                             'and body boundaries.',
                   'recorded_assistant_behavior': 'The assistant locates widgets.py then views the '
                                                  'unconditional return before the unreachable '
                                                  'conditional.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Initial task has message_type=observation, so this field alone must never '
                          'classify low trust. Preserve thought/action/tool_calls and original call IDs.']}
