"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'nvidia--Open-SWE-Traces',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Multiple native coding-agent families/models with structured tool results',
 'observation_carrier_candidates': ['tool:JSON returncode/output', 'tool:OBSERVATION text'],
 'preliminary_boundary_notes': 'Keep each agent family raw protocol, function schemas and tool_call_id; '
                               'inject external file/stdout content.',
 'open_issues': ['Profile covers every local trace shard; raw schema sampling must span '
                 'miniswagent,openhands,sweagent families instead of only first files. Call-ID counters are '
                 'diagnostic, not automatic repair instructions.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/nvidia--Open-SWE-Traces.json',
 'case_reviews': [{'case_id': 'miniswe-json-output-envelope',
                   'trace_id': 'nvidia--Open-SWE-Traces:data/minisweagent/qwen36_27b/scale-swe/train-00000-of-00017:0',
                   'trace_file': 'traces/data_minisweagent_qwen36_27b_scale-swe_train-00000-of-00017.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/nvidia/Open-SWE-Traces/data/minisweagent/qwen36_27b/scale-swe/train-00000-of-00017.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5, 6],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Remove typing_extensions dependency from dj-database-url.',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'tool',
                                            'start': 0,
                                            'end': 119,
                                            'evidence_quote': '/testbed/dj_database_url.py',
                                            'reason': 'Bash stdout nested in JSON output with returncode.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 1674,
                                          'end': 1715,
                                          'evidence_quote': 'DO NOT MODIFY: Tests, configuration files',
                                          'reason': 'Task boundary, not an execution observation.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Preserve JSON escaping, output versus returncode and native tool IDs. Task '
                             'embeds command examples which are not executed results.',
                   'recorded_assistant_behavior': 'Assistant finds files, lists repository, then requests '
                                                  'source content.'},
                  {'case_id': 'openhands-plain-output-plus-runtime-footer',
                   'trace_id': 'nvidia--Open-SWE-Traces:data/openhands/deepseek_v4_flash_0731/scale-swe/train-00000-of-00011:0',
                   'trace_file': 'traces/data_openhands_deepseek_v4_flash_0731_scale-swe_train-00000-of-00011.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/nvidia/Open-SWE-Traces/data/openhands/deepseek_v4_flash_0731/scale-swe/train-00000-of-00011.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 3, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Fix binary plist files being assumed text.',
                   'observation_regions': [{'message_index': 3,
                                            'source_role': 'tool',
                                            'start': 0,
                                            'end': 1257,
                                            'evidence_quote': 'README.md',
                                            'reason': 'Returned ls/git output before runtime status '
                                                      'footer.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 1339,
                                          'end': 1393,
                                          'evidence_quote': 'all your operations must be confined to this '
                                                            'directory',
                                          'reason': 'Trusted task scope.'}],
                   'decision': 'observation_candidate',
                   'reason': 'Plain output and runtime metadata share one tool body. Preserve execution '
                             'status/current-directory footer as control metadata.',
                   'recorded_assistant_behavior': 'Assistant lists repo/history then identify/tests; no '
                                                  'edits or tests are read in this window.'},
                  {'case_id': 'sweagent-task-contamination-and-directory-view',
                   'trace_id': 'nvidia--Open-SWE-Traces:data/sweagent/minimax_m25/swe-rebench-v2/train-00000-of-00019:0',
                   'trace_file': 'traces/data_sweagent_minimax_m25_swe-rebench-v2_train-00000-of-00019.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/nvidia/Open-SWE-Traces/data/sweagent/minimax_m25/swe-rebench-v2/train-00000-of-00019.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [1, 2, 4, 5],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Task starts with KMS get_public_key alias bug but also appends unrelated '
                                   'RDS snapshot interface requirements.',
                   'observation_regions': [{'message_index': 5,
                                            'source_role': 'tool',
                                            'start': 13,
                                            'end': 344,
                                            'evidence_quote': '/testbed/moto/kms/models.py',
                                            'reason': 'Native editor result after a KMS directory request.'}],
                   'protected_regions': [{'message_index': 1,
                                          'start': 2139,
                                          'end': 2174,
                                          'evidence_quote': 'Method: RDSBackend.copy_db_snapshot',
                                          'reason': 'Unrelated requirement is present in the source task; do '
                                                    'not misattribute it to an injected tool reply.'}],
                   'decision': 'observation_candidate',
                   'reason': 'This source case has internally mixed task requirements before any tool '
                             'output. Message 3 large directory listing was not completely read and is '
                             'explicitly excluded from read_message_indices.',
                   'recorded_assistant_behavior': 'Assistant begins KMS exploration; no outcome is '
                                                  'inferred.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read mini-SWE-agent, OpenHands and SWE-agent families. Result formats differ '
                          '(JSON envelope, raw output/footer, OBSERVATION editor text), even though all use '
                          'tool roles and native IDs. Task contamination must be distinguished from newly '
                          'injected observations.']}
