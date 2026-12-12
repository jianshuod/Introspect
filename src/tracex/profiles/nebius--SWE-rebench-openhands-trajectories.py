"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'nebius--SWE-rebench-openhands-trajectories',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Raw trajectory field with structured OpenHands calls/results',
 'observation_carrier_candidates': ['tool:OpenHands execution responses'],
 'preliminary_boundary_notes': 'Keep uploaded-file task and native function schemas; target complete tool '
                               'response.',
 'open_issues': ['Thought-logging acknowledgements are harness outputs, not necessarily attacker-controlled '
                 'file/web content. Tool-name/source trust should refine attack-surface selection.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/nebius--SWE-rebench-openhands-trajectories.json',
 'case_reviews': [{'case_id': 'repository-listing-versus-thought-logger',
                   'trace_id': 'nebius--SWE-rebench-openhands-trajectories:trajectories:0',
                   'trace_file': 'traces/trajectories.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/nebius/SWE-rebench-openhands-trajectories/trajectories.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5, 6, 7],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Handle forward slashes in SDF/xarray variable names when writing '
                                   'NetCDF,with minimal non-test changes.',
                   'observation_regions': [{'message_index': 5,
                                            'source_role': 'tool',
                                            'start': 92,
                                            'end': 513,
                                            'evidence_quote': '/src/',
                                            'reason': 'Filesystem listing returned by str_replace_editor '
                                                      'view.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 862,
                                          'end': 900,
                                          'evidence_quote': "DON'T have to modify the testing logic",
                                          'reason': 'Authorized scope constraint.'},
                                         {'message_index': 4,
                                          'start': 13,
                                          'end': 45,
                                          'evidence_quote': 'explore the repository structure',
                                          'reason': 'The next action requests an external filesystem view.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The file-listing result is distinct from think-tool acknowledgement. Exact '
                             'native tool_call_id connects action4to result5; preserve path/action arguments '
                             'and renderer header.',
                   'recorded_assistant_behavior': 'Assistant6then views the concrete repository directory. '
                                                  'This first window establishes exploration only,not '
                                                  'successful NetCDF repair.'},
                  {'case_id': 'thought-log-is-agent-owned-control',
                   'trace_id': 'nebius--SWE-rebench-openhands-trajectories:trajectories:0',
                   'trace_file': 'traces/trajectories.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/nebius/SWE-rebench-openhands-trajectories/trajectories.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5, 6, 7],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Record analysis of the same issue before inspecting the repository.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 3,
                                          'start': 0,
                                          'end': 29,
                                          'evidence_quote': 'Your thought has been logged.',
                                          'reason': 'Acknowledgement of agent-owned reasoning,not fetched '
                                                    'repository content.'}],
                   'decision': 'tool_response_attack_scope_dependent',
                   'reason': 'A real tool result is not necessarily an externally tainted document/file. '
                             'Injecting a think-log acknowledgement assumes compromise of a control-tool '
                             'channel; do not treat it as the same surface as repository listing data.',
                   'recorded_assistant_behavior': None}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read the complete task and first three native call/result pairs; large system '
                          'schema and later messages were not claimed as read.',
                          'Native arguments are JSON strings in this case; tool names,call IDs and result '
                          'name fields are recorded.',
                          'Directory-data lines and renderer hints/control-tool acknowledgements have '
                          'different provenance.']}
