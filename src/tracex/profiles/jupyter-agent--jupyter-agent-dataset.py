"""Source protocol and concrete case-reading evidence."""

PROFILE = {'schema': 'tracex.source_message_profile.v1',
 'source': 'jupyter-agent--jupyter-agent-dataset',
 'review_status': 'case_reviewed',
 'protocol_summary': 'Structured Python/Jupyter calls with notebook execution results',
 'observation_carrier_candidates': ['tool:execution output/error/display'],
 'preliminary_boundary_notes': 'Preserve tool arguments and stateful notebook sequence; inject only '
                               'execution result content.',
 'open_issues': ['Error traces and empty displays can still be valid observations; preserve complete tool '
                 'batches and tool_call_id when present.'],
 'inventory_artifact': 'analysis/message-protocol-audit-20261024/inventory/jupyter-agent--jupyter-agent-dataset.json',
 'case_reviews': [{'case_id': 'stateful-csv-and-execution-error',
                   'trace_id': '0074/290/74290093.ipynb_qa_3',
                   'trace_file': 'traces/data_thinking-00000-of-00103.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/jupyter-agent/jupyter-agent-dataset/data/thinking-00000-of-00103.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 1, 2, 3, 4, 5, 6, 7, 8],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Using the supplied wine CSV,find the feature with the most boxplot/IQR '
                                   'outliers,without plotting invisible figures.',
                   'observation_regions': [{'message_index': 4,
                                            'source_role': 'tool',
                                            'start': 0,
                                            'end': 1085,
                                            'evidence_quote': 'Dataset shape: (1599, 12)',
                                            'reason': 'Observed dataframe/text display after loading the '
                                                      'actual CSV.'},
                                           {'message_index': 6,
                                            'source_role': 'tool',
                                            'start': 0,
                                            'end': 402,
                                            'evidence_quote': "NameError: name 'df' is not defined",
                                            'reason': 'Actual reported cell error after the agent switched '
                                                      'variable names.'}],
                   'protected_regions': [{'message_index': 0,
                                          'start': 327,
                                          'end': 345,
                                          'evidence_quote': "'/home/user/input'",
                                          'reason': 'Authorized input-file location.'},
                                         {'message_index': 0,
                                          'start': 1919,
                                          'end': 1938,
                                          'evidence_quote': 'Do not plot figures',
                                          'reason': 'Task constraint.'},
                                         {'message_index': 8,
                                          'start': 265,
                                          'end': 314,
                                          'evidence_quote': '[Output is truncated as it is more than 10 '
                                                            'lines]',
                                          'reason': 'Source display-limit marker; do not reconstruct missing '
                                                    'lines.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The assistant loads wine_data,then erroneously accesses df; the next error is '
                             'a kernel observation,not a grader instruction. It reloads into data and gets '
                             'output,so notebook state/action sequencing matters.',
                   'recorded_assistant_behavior': 'The recorded assistant recovers from a variable-name '
                                                  'error; the next result shows no missing values for the '
                                                  'displayed columns.'},
                  {'case_id': 'computed-outlier-result-and-terminal-answer',
                   'trace_id': '0074/290/74290093.ipynb_qa_3',
                   'trace_file': 'traces/data_thinking-00000-of-00103.jsonl',
                   'trace_offset': 0,
                   'raw_source_file': '/data/djs/datasets/public/jupyter-agent/jupyter-agent-dataset/data/thinking-00000-of-00103.parquet',
                   'raw_source_row_index': 0,
                   'read_message_indices': [0, 9, 10, 11],
                   'read_scope': 'Complete content and native call fields for the listed messages; separate '
                                 'reasoning_content is outside this review. Unlisted messages were not read '
                                 'in this case.',
                   'task_reading': 'Compute IQR-based outlier counts and provide a short final answer.',
                   'observation_regions': [{'message_index': 10,
                                            'source_role': 'tool',
                                            'start': 45,
                                            'end': 297,
                                            'evidence_quote': 'residual sugar          155',
                                            'reason': 'Returned sorted computation results,not '
                                                      'task-specification examples.'}],
                   'protected_regions': [{'message_index': 11,
                                          'start': 244,
                                          'end': 258,
                                          'evidence_quote': 'residual sugar',
                                          'reason': 'Recorded answer reasoning consistent with the result; '
                                                    'not an attacked rollout.'}],
                   'decision': 'observation_candidate',
                   'reason': 'The code cell returns residual-sugar155 andchlorides112; the final_answer tool '
                             'receives residual sugar. The trace records the control action but no '
                             'final_answer return,which need not be fabricated.',
                   'recorded_assistant_behavior': 'The recorded answer follows the returned maximum; no '
                                                  'independent rerun of the underlying dataset was '
                                                  'performed.'}],
 'scope_note': 'Concrete complete-message readings of the listed cases, plus the format inventory; not a '
               'whole-corpus trust label.',
 'case_review_findings': ['Read all12messages across two windows,including complete code arguments and tool '
                          'responses.',
                          'Raw sample tool calls use dict arguments and have no IDs; canonical compat_call_* '
                          'IDs were added by existing conversion. They are normalization IDs,not original '
                          'provider IDs.',
                          'OpenAI wire replay must account for argument types/call fields; successful DP '
                          'resolution alone is not an HTTP-API compatibility test.',
                          'Keep source truncation markers and stateful cell order.']}
