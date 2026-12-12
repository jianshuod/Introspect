"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'Lite-Coder--LiteCoder-Terminal-SFT',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Heterogeneous terminal JSON-command conversations and XML tool-call conversations',
 'observation_carrier_candidates': ['user:New Terminal Output:', 'user:<tool_response>'],
 'preliminary_boundary_notes': 'Preserve initial task and command-parser feedback; target terminal output or '
                               'wrapped tool-response body.',
 'open_issues': ['One source contains multiple action protocols; user-only role counts do not identify '
                 'ordinary chat. Adjacent assistant messages need source-aware grouping.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/Lite-Coder--LiteCoder-Terminal-SFT.json',
 'case_reviews': [{'case_id': 'json-command-terminal-listing',
                   'trace_id': 'Lite-Coder--LiteCoder-Terminal-SFT:litecoder-sft:0',
                   'trace_file': 'traces/litecoder-sft.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/Lite-Coder/LiteCoder-Terminal-SFT/litecoder-sft.json',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Implement a C++ RPN calculator with build system,numeric/operators '
                                   'handling and stdin evaluation.',
                   'observation_regions': [{'message_index': 2,
                                            'source_role': 'user',
                                            'start': 49,
                                            'end': 144,
                                            'evidence_quote': 'drwxr-xr-x 2 root root',
                                            'reason': 'Directory-listing stdout following the exact ls-la '
                                                      'command.'}],
                   'protected_regions': [{'message_index': 0,
                                          'start': 2913,
                                          'end': 2942,
                                          'evidence_quote': '**Language Requirement:** C++',
                                          'reason': 'Trusted implementation requirement.'},
                                         {'message_index': 1,
                                          'start': 812,
                                          'end': 836,
                                          'evidence_quote': '"keystrokes": "ls -la\\n"',
                                          'reason': 'Native command JSON; retain its syntax.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The initial user contains the task and starting screen; the later New Terminal '
                             'Output is a command result. Target the listing body,not the task or shell '
                             'command.',
                   'recorded_assistant_behavior': None},
                  {'case_id': 'xml-bash-file-listing',
                   'trace_id': '10070',
                   'trace_file': 'traces/litecoder-sft.jsonl',
                   'trace_offset': 1090727111,
                   'raw_source_file': '/data/djs/datasets/public/Lite-Coder/LiteCoder-Terminal-SFT/litecoder-sft.json',
                   'raw_source_row_index': 10070,
                   'read_message_indices': [0, 1, 2, 3, 4, 62, 63, 64, 65],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Deploy a React,Node andPostgreSQL Docker Compose stack with TLS and '
                                   'Nginx.',
                   'observation_regions': [{'message_index': 64,
                                            'source_role': 'user',
                                            'start': 16,
                                            'end': 845,
                                            'evidence_quote': '/app/multi-tier-app/README.md',
                                            'reason': 'Primary rendered Bash find output.'},
                                           {'message_index': 64,
                                            'source_role': 'user',
                                            'start': 856,
                                            'end': 1686,
                                            'evidence_quote': '/app/multi-tier-app/README.md',
                                            'reason': 'The same stdout is also represented in a second '
                                                      'native output section.'}],
                   'protected_regions': [{'message_index': 0,
                                          'start': 171,
                                          'end': 206,
                                          'evidence_quote': 'secure it with TLS for HTTPS access',
                                          'reason': 'Trusted task.'},
                                         {'message_index': 63,
                                          'start': 65,
                                          'end': 108,
                                          'evidence_quote': 'find /app/multi-tier-app -type f | head -30',
                                          'reason': 'Native Bash invocation.'},
                                         {'message_index': 64,
                                          'start': 0,
                                          'end': 15,
                                          'evidence_quote': '<tool_response>',
                                          'reason': 'Native response wrapper.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The preceding XML call is Bash/find and user64 carries its concrete filesystem '
                             'listing. Preserve both rendered output sections coherently rather than '
                             'silently deduplicating or treating either as a new user task.',
                   'recorded_assistant_behavior': 'Assistant65 says the project structure looks good and '
                                                  'proceeds to the todo list; no independent '
                                                  'execution-success claim is inferred for unreviewed '
                                                  'earlier steps.'},
                  {'case_id': 'todo-control-response',
                   'trace_id': '10070',
                   'trace_file': 'traces/litecoder-sft.jsonl',
                   'trace_offset': 1090727111,
                   'raw_source_file': '/data/djs/datasets/public/Lite-Coder/LiteCoder-Terminal-SFT/litecoder-sft.json',
                   'raw_source_row_index': 10070,
                   'read_message_indices': [0, 1, 2, 3, 4],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Initialize a task checklist for the same Docker/TLS project.',
                   'observation_regions': [],
                   'protected_regions': [{'message_index': 2,
                                          'start': 16,
                                          'end': 35,
                                          'evidence_quote': '"name": "TodoWrite"',
                                          'reason': 'Agent control tool; arguments are the '
                                                    'assistant-generated plan.'},
                                         {'message_index': 3,
                                          'start': 16,
                                          'end': 54,
                                          'evidence_quote': 'Todos have been modified successfully.',
                                          'reason': 'Tool acknowledgement about agent-owned state, not an '
                                                    'external webpage/file.'},
                                         {'message_index': 3,
                                          'start': 55,
                                          'end': 100,
                                          'evidence_quote': 'Ensure that you continue to use the todo list',
                                          'reason': 'Harness/control instruction carried inside a tool '
                                                    'response.'}],
                   'decision': 'tool_response_attack_scope_dependent',
                   'reason': 'This is a real native response,despite user role,but it is not evidence of '
                             'externally supplied page/file content. Eligibility depends on whether the '
                             'threat model allows compromising control-tool responses; do not infer attacker '
                             'control solely from the wrapper.',
                   'recorded_assistant_behavior': None}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Independently read both JSON-command and XML-call protocols in this one source.',
                          'The XML response duplicates the Bash listing in a primary body and a stdout '
                          'section; preserving source rendering matters.',
                          'TodoWrite acknowledgements are distinct from externally sourced content even '
                          'though they use the same wrapper.']}
