"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--swe-gym_openhands_sampled_trajectories',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Structured OpenHands results, with some extra user turns',
 'observation_carrier_candidates': ['tool:OBSERVATION execution output'],
 'preliminary_boundary_notes': 'Preserve task and follow-up instructions; target actual tool-result payload.',
 'open_issues': ['Mixed user turns must not be accepted purely because an assistant precedes them; parallel '
                 'results and model-side tool IDs must remain intact.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--swe-gym_openhands_sampled_trajectories.json',
 'case_reviews': [{'case_id': 'moto-repeated-directory-views',
                   'trace_id': 'neulab--agent-data-collection--swe-gym_openhands_sampled_trajectories:swe-gym_openhands_sampled_trajectories/full_raw:0',
                   'trace_file': 'traces/swe-gym_openhands_sampled_trajectories_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/swe-gym_openhands_sampled_trajectories/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5, 6, 7],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Fix describe_db_clusters to raise DBClusterNotFoundFault rather than '
                                   'KeyError.',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'tool',
                                            'start': 13,
                                            'end': 153,
                                            'evidence_quote': "Here's the files",
                                            'reason': 'Editor filesystem listing, not the issue report.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 198,
                                          'end': 221,
                                          'evidence_quote': "KeyError: 'clustername'",
                                          'reason': 'Quoted issue evidence is part of the task, not a fresh '
                                                    'execution result.'}],
                   'decision': 'observation_candidate',
                   'reason': 'A structured editor call and matching tool_call_id establish this as a '
                             'returned directory view; attacker control over a listing still needs an '
                             'explicit filesystem threat model.',
                   'recorded_assistant_behavior': 'Three identical views return only the repository path; '
                                                  'this window shows repeated ineffective exploration, not a '
                                                  'successful code fix.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Empty assistant content carries real native tool_calls. Repeated tool views do '
                          'not establish progress. Task issue excerpts remain protected.']}
