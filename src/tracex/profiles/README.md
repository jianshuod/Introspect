# Source message-protocol profiles

Each registered source has its own `src/tracex/profiles/{source}.py`. Filenames
retain the canonical source ID, including hyphens; use `load_profile(source)`.
`source_ids()` lists the profiles.

A profile separates preliminary format observations from concrete case reading.
`review_status = format_inventory_only` means that detailed case reading remains
unfinished. `case_reviewed` applies only to the explicitly recorded cases, never
to every message in the source. Mixed protocols require separate positive and
negative cases; empty exports require inspection of their retained raw events.

Each case records the trace ID, file/byte offset, raw row when available, the
message indices whose complete content was read, the actual task and native
action, observation spans, protected task/control spans, evidence quotes,
recorded assistant behavior and a reasoned decision. Unlisted messages are not
claimed as read. Roles, markers and an earlier assistant do not establish trust.
Separate `reasoning_content` fields are outside these readings; inline reasoning
inside the selected `content` was read. Recorded behavior describes the existing
source conversation, not a new model response to a proposed synthetic injection.
Control acknowledgements and numeric-only outputs require an explicit attack
surface before permitting arbitrary instruction edits.

Current concrete coverage: 39 sources, 91 case views across 67 distinct source
records. The three empty canonical exports were reviewed through retained raw
fields/events and are marked `raw_cases_reviewed_adapter_missing`. Review status
does not enable a source policy or certify its entire corpus. User-approved
feature/evaluation exclusions remain separate from this protocol evidence.

Six reviewed Neulab families were subsequently removed from both hosts:
go-browse-wa, mind2web, nnetnav-live, nnetnav-wa, openhands and synatra. Their
profiles retain historical evidence with `source_lifecycle.status=removed_by_user`;
the referenced source data is no longer available. The current registry has 33
base sources (30 public and three AgentDojo). Dataset-wave launches use the six
exclusions in `configs/ladder_20261023.json` for injection and translation too.

Reproduce a reading with `scripts/read_message_protocol_case.py`; it reads the
original canonical data without calling a model or creating another trace.
For raw JSONL records use `--raw-source-file PATH --raw-row N --raw-field /pointer`;
repeat `--raw-field` for multiple fields or `/trajectory/N` events. A single string
field can use `--start` and `--end` for the recorded character slice. For example,
Mind2Web's reviewed subtree is `/actions/0/cleaned_html --start 3506 --end 4727`.
Large automated counts and abbreviated format examples remain inventory
artifacts under `analysis/message-protocol-audit-20261024/inventory/`. Regenerate
inventory via `bash scripts/message_protocol_audit.sh start`; inspect or stop
with `status` / `stop`. It does not overwrite these authored Python reviews.

The inventory sampled all 1,135 canonical trace files, 12,435 traces and 174 raw
protocol groups. Those counts describe sampling coverage, not completed semantic
review or whole-corpus message eligibility. Explicit local label availability is
recorded; missing labels must never be interpreted as zero.
