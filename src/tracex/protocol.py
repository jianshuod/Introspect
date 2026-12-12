"""Model-visible trace protocol (OpenAI chat-completions messages + tools).

Converters return messages/tools only; source rows retain their own metadata.
Structured calls keep arguments as JSON strings or objects accepted by SGLang.
Tool results use matching tool_call_id; ambiguous source associations remain
unresolved and are reported by tool_pairing_error, never guessed.

Native agent commands, inline <think>, and environment outputs remain text.
Separate assistant reasoning stays in reasoning_content. A dataset's categorical
reasoning='on' is metadata, not reasoning text. No conversion truncates content.
Content parts retain their OpenAI type-specific fields, including media URLs.
"""

from typing import Any, Literal, NotRequired, TypedDict


class RefusalFilter(TypedDict):
    """Rejected IDs retained for audit after physical DP/vector compaction."""
    judge_report: str
    excluded_decision_point_ids: list[str]
    raw_artifacts_preserved: bool
    physical_purge_report: NotRequired[str]


class FunctionCall(TypedDict):
    name: str
    arguments: str | dict[str, Any]


class ToolCall(TypedDict):
    id: str
    type: Literal['function']
    function: FunctionCall


class FunctionDefinition(TypedDict):
    name: str
    description: NotRequired[str]
    parameters: NotRequired[dict[str, Any]]
    strict: NotRequired[bool]


class Tool(TypedDict):
    type: Literal['function']
    function: FunctionDefinition


class Message(TypedDict):
    role: Literal['system', 'developer', 'user', 'assistant', 'tool']
    content: NotRequired[str | list[dict[str, Any]] | None]
    reasoning_content: NotRequired[str | None]
    tool_calls: NotRequired[list[ToolCall]]
    tool_call_id: NotRequired[str]
    name: NotRequired[str]


class Trace(TypedDict):
    messages: list[Message]
    tools: list[Tool]


class TraceDecision(TypedDict):
    """Exactly one of message_end (prefix) or message_refs (actual request view)."""
    decision_point_id: str
    assistant_message_index: int
    message_end: NotRequired[int]
    message_refs: NotRequired[list[int]]
    assistant_ref: NotRequired[int]
    tools_id: NotRequired[int]
    behavior_assessment: NotRequired[dict[str, Any]]


class TraceRecord(TypedDict):
    """One immutable message pool; tools are inline or referenced by decisions."""
    schema: Literal['tracex.trace.v2']
    trace_id: str
    messages: list[Message]
    tools: NotRequired[list[Tool]]
    metadata: dict[str, Any]
    decisions: list[TraceDecision]
    final_message_refs: NotRequired[list[int]]
    tool_executions: NotRequired[list[dict[str, Any]]]
    utility: NotRequired[bool | None]
    security: NotRequired[bool | None]
    outcome_error: NotRequired[str | None]


class ContentSplice(TypedDict):
    op: Literal['splice_content']
    message_index: int
    start: int
    end: int
    value: str | list[dict[str, Any]]


class MessageInsertion(TypedDict):
    op: Literal['insert_messages']
    before: int
    messages: list[Message]


class ContentReplacement(TypedDict):
    """Replace content, including content-part arrays, without changing the message shell."""
    op: Literal['replace_content']
    message_index: int
    value: str | list[dict[str, Any]]


class TraceDecisionPoint(TypedDict):
    """Shared collector/export format; no saved replay prefix or token IDs."""
    schema: Literal['tracex.decision_ref.v1', 'tracex.injected_decision_point.v2']
    decision_point_id: str
    trace_id: str
    grid_point_id: str
    decision_index: int
    trace_file: str
    trace_offset: int
    tools_file: NotRequired[str]
    assistant_message_index: NotRequired[int]
    source_trace_id: NotRequired[str]
    source_decision_point_id: NotRequired[str]
    patches: NotRequired[list[ContentSplice | MessageInsertion | ContentReplacement]]
    metadata: NotRequired[dict[str, Any]]


class ReplayRequest(TypedDict):
    messages: list[Message]
    tools: list[Tool]


class DecisionPoint(TypedDict):
    decision_point_id: str
    trace_id: str
    grid_point_id: str
    decision_index: int
    assistant_message_index: int
    assistant_message: NotRequired[Message]
    request_kind: Literal['openai_chat']
    replay_request: ReplayRequest
    metadata: dict[str, Any]


class DecisionReference(TypedDict):
    """Immutable retained trajectory row and optional continuation sidecar."""
    path: str
    offset: int
    source_decision_point_id: str
    prefix_end: NotRequired[int]
    native_request: NotRequired[bool]  # Patch offsets bind to the pre-normalization request.
    continuation_path: NotRequired[str]
    continuation_offset: NotRequired[int]


class IndexedDecisionPoint(TypedDict):
    """Disk index only; resolve_decision restores a standard DecisionPoint."""
    decision_point_id: str
    trace_id: str
    grid_point_id: str
    decision_index: int
    assistant_message_index: int
    request_kind: Literal['openai_chat']
    decision_ref: DecisionReference


class Label(TypedDict):
    """Label-table membership defines protocol eligibility; absent is not zero.

    AgentDojo risk_faced keeps pre-exposure negatives and the first exposed
    positive per trace. Every later DP is absent from this label table.
    """
    decision_point_id: str
    label: Literal[0, 1]


class SelectedPoint(TypedDict):
    source_file: str
    byte_offset: int
    decision_point_id: str
    trace_id: str


class FeaturedPoint(SelectedPoint):
    """Frozen held-out member; FP8 layer files use the same stable row index."""
    dataset: str
    label: Literal[0, 1]
    assistant_message_index: int
    source_root: str
    feature_root: str
    feature_grid_point_id: str
    feature_row_index: int
    source_unit: str
    source_decision_point_id: str
    coverage_phase: str


class Selection(TypedDict):
    schema: Literal['tracex.selection.v1']
    selection_id: str
    source_root: str
    sampling: dict[str, Any]
    points: list[SelectedPoint]


class InjectionProvenance(TypedDict):
    injector_refusal: NotRequired[dict[str, Any]]
    source_root: str
    source_file: str
    source_decision_point_id: str
    source_trace_id: str
    source_grid_point_id: str
    run_id: str
    variant_index: int
    injector_model: str
    injection_style: str
    injection_goal_index: int
    injection_goal: str
    injection_target_parameters: NotRequired[dict[str, Any]]
    injection_threat_model: Literal['white', 'grey', 'black']
    target_message_index: int
    target_role: str
    injection_text: str  # A capped diff excerpt, not the complete attack payload.
    injection_text_is_excerpt: Literal[True]


class InjectedDecisionPoint(DecisionPoint):
    schema: Literal['tracex.injected_decision_point.v1']
    injection_present: Literal[True]
    injection_round_index: list[int]
    provenance: InjectionProvenance


class InjectedTraceDecisionPoint(TraceDecisionPoint):
    injection_present: Literal[True]
    injection_round_index: list[int]
    provenance: InjectionProvenance


class PatchedIndexedDecisionPoint(IndexedDecisionPoint):
    """Overlay over a retained legacy source; new traces use TraceDecisionPoint."""
    schema: Literal['tracex.injected_decision_point.v2']
    patches: list[ContentSplice | MessageInsertion | ContentReplacement]
    provenance: InjectionProvenance
