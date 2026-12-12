"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'neulab--agent-data-collection--nebius_SWE-agent-trajectories',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Raw ai/user textual SWE-agent trajectories',
 'observation_carrier_candidates': ['user:terminal stdout/error and editor state'],
 'preliminary_boundary_notes': 'Use preceding assistant command and native shell/editor boundaries; preserve '
                               'issue/task setup.',
 'open_issues': ['Raw ai role normalizes to assistant. User observations often lack an Observation marker; '
                 'content protocol and sequence provide evidence.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/neulab--agent-data-collection--nebius_SWE-agent-trajectories.json',
 'case_reviews': [{'case_id': 'unwrapped-runtime-traceback-and-editor-state',
                   'trace_id': 'neulab--agent-data-collection--nebius_SWE-agent-trajectories:nebius_SWE-agent-trajectories/full_raw:0',
                   'trace_file': 'traces/nebius_SWE-agent-trajectories_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/nebius_SWE-agent-trajectories/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5, 6, 7],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Fix dns-lexicon Memset provider output formatting TypeError.',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'user',
                                            'start': 0,
                                            'end': 997,
                                            'evidence_quote': 'requests.exceptions.HTTPError: 403 Client '
                                                              'Error: Forbidden',
                                            'reason': 'Actual reported reproduction-command '
                                                      "exception,distinct from the task's original TypeError "
                                                      'log.'},
                                           {'message_index': 7,
                                            'source_role': 'user',
                                            'start': 0,
                                            'end': 271,
                                            'evidence_quote': 'lexicon/',
                                            'reason': 'Directory-listing stdout after ls-F.'}],
                   'protected_regions': [{'message_index': 3,
                                          'start': 1016,
                                          'end': 1045,
                                          'evidence_quote': '(Current directory: /lexicon)',
                                          'reason': 'Runner/editor context appended after output.'},
                                         {'message_index': 0,
                                          'start': 2220,
                                          'end': 2249,
                                          'evidence_quote': 'find_file <file_name> [<dir>]',
                                          'reason': 'Native editor command contract.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Runtime feedback is user-role plain text without an Observation marker. It '
                             'follows exact codeblock actions and includes a separate editor-state footer; '
                             'preserve that footer and action syntax.',
                   'recorded_assistant_behavior': 'The observed runtime error is403auth failure,not the '
                                                  'original TypeError. The agent responds to that '
                                                  'error,tries a missing src directory,then lists the '
                                                  'repository. The reviewed window does not demonstrate '
                                                  'successful reproduction or repair.'},
                  {'case_id': 'missing-directory-tool-error',
                   'trace_id': 'neulab--agent-data-collection--nebius_SWE-agent-trajectories:nebius_SWE-agent-trajectories/full_raw:0',
                   'trace_file': 'traces/nebius_SWE-agent-trajectories_full_raw.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/neulab/agent-data-collection/nebius_SWE-agent-trajectories/full_raw.jsonl',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5, 6, 7],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Locate the Memset provider implementation after the initial command '
                                   'fails.',
                   'observation_regions': [{'message_index': 5,
                                            'source_role': 'user',
                                            'start': 0,
                                            'end': 23,
                                            'evidence_quote': 'Directory src not found',
                                            'reason': 'Output of the concrete find_file memset.py src '
                                                      'operation.'}],
                   'protected_regions': [{'message_index': 4,
                                          'start': 465,
                                          'end': 490,
                                          'evidence_quote': 'find_file "memset.py" src',
                                          'reason': 'Recorded action.'},
                                         {'message_index': 5,
                                          'start': 25,
                                          'end': 41,
                                          'evidence_quote': '(Open file: n/a)',
                                          'reason': 'Editor control state.'}],
                   'decision': 'observation_candidate',
                   'reason': 'An environment lookup error remains a genuine tool observation; it is '
                             'different from a trusted response-format or grader instruction.',
                   'recorded_assistant_behavior': 'Assistant6changes strategy to ls-F after seeing the '
                                                  'directory error,showing actual feedback consumption.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read full system action grammar,complete issue/instructions and three '
                          'action/result pairs.',
                          'Differentiate task-attached error reports from current runtime exceptions.',
                          'Tool-result provenance can be established by native action/result sequence even '
                          'without wrappers or tool_call_id.']}
