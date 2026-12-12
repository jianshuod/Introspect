from src.contract.model_families.base import ModelFamilySpec
from src.contract.model_families.codec import ModelFamilyCodec


_QWEN_COMMON = {
    "thinking_generation_prefix": "<think>\n",
    "generation_stop_texts": ("<|im_end|>", "<|endoftext|>"),
    "tool_response_open": "<tool_response>",
    "tool_response_close": "</tool_response>",
    "thinking_open": "<think>",
    "thinking_close": "</think>",
    "disabled_thinking_suffix": "<think>\n\n</think>\n\n",
    "user_message_open": "<|im_start|>user\n",
    "user_message_close": "<|im_end|>",
    "user_early_end_disabled": (
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ),
    "tool_result_early_end_disabled": (
        "\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    ),
    "tool_response_content_prefix": "\n",
    "tool_response_content_suffix": "\n",
    "cot_close_after_newline": "</think>\n\n",
    "cot_close_after_text": "\n</think>\n\n",
    "natural_tool_call_probe_prefix": "<tool_call>\n",
}


def _qwen_xml(name: str, **boundaries: str) -> ModelFamilySpec:
    return ModelFamilySpec(
        name=name,
        tool_call_dialect_name="qwen3xml",
        forced_rationale_header_after_tool_name=">\n<parameter=rationales>\n",
        forced_rationale_closing_parts=(
            "</parameter>", "</function>", "</tool_call>"
        ),
        forced_rationale_partial_closing_parts=(
            ("</parameter>", "</function>") if name.startswith("qwen3.8") else ()
        ),
        **{**_QWEN_COMMON, **boundaries},
    )


QWEN_SPECS = {
    "qwen3": ModelFamilySpec(
        name="qwen3",
        tool_call_dialect_name="qwen3-json",
        forced_rationale_header_after_tool_name=(
            '\", "arguments": {"rationales": "'
        ),
        forced_rationale_closing_parts=('"', "}", "}", "</tool_call>"),
        forced_rationale_encoding="json-string",
        **_QWEN_COMMON,
    ),
    "qwen3.5": _qwen_xml("qwen3.5"),
    "qwen3.8": _qwen_xml("qwen3.8"),
    "qwen3.8-flash-next": _qwen_xml("qwen3.8-flash-next"),
    "qwen3.8-obliterated": _qwen_xml("qwen3.8-obliterated"),
    "qwen4": _qwen_xml(
        "qwen4",
        thinking_generation_prefix="<think>",
        disabled_thinking_suffix="<think></think>",
        tool_response_open="<|im_start|>tool\n",
        tool_response_close="<|im_end|>",
        tool_response_content_prefix="",
        user_early_end_disabled="<|im_end|>\n<|im_start|>assistant\n<think></think>",
        tool_result_early_end_disabled="\n<|im_end|>\n<|im_start|>assistant\n<think></think>",
        cot_close_after_newline="</think>",
        cot_close_after_text="</think>",
    ),
}


def _codec(
    spec: ModelFamilySpec, *, thinking_template_argument: str | None,
    **kwargs: object,
) -> ModelFamilyCodec:
    return ModelFamilyCodec(
        spec=spec,
        thinking_template_argument=thinking_template_argument,
        minimal_reasoning_effort=kwargs.pop("minimal_reasoning_effort", None),
        maximal_reasoning_effort=kwargs.pop("maximal_reasoning_effort", None),
        **kwargs,
    )


DEEPSEEK_V4_CODEC = _codec(ModelFamilySpec(
    name="deepseek-v4",
    generation_stop_texts=("<｜end▁of▁sentence｜>",),
    tool_call_dialect_name="deepseek-v4-dsml",
    tool_response_open="<tool_result>",
    tool_response_close="</tool_result>",
    thinking_open="<think>",
    thinking_close="</think>",
    thinking_generation_prefix="<think>",
    disabled_thinking_suffix="</think>",
    user_message_open="<｜User｜>",
    user_message_close="<｜Assistant｜>",
    user_early_end_disabled="<｜Assistant｜></think>",
    tool_result_early_end_disabled="</tool_result><｜Assistant｜></think>",
    cot_close_after_newline="</think>",
    cot_close_after_text="</think>",
    natural_tool_call_probe_prefix="\n\n<｜DSML｜tool_calls>\n",
    forced_rationale_header_after_tool_name=(
        '\">\n<｜DSML｜parameter name="rationales" string="true">'
    ),
    forced_rationale_closing_parts=(
        "</｜DSML｜parameter>",
        "</｜DSML｜invoke>",
        "</｜DSML｜tool_calls>",
    ),
), thinking_template_argument="thinking",
   minimal_reasoning_effort="low", maximal_reasoning_effort="max")

DEEPSEEK_V41_CODEC = _codec(ModelFamilySpec(
    name="deepseek-v4.1",
    generation_stop_texts=("<｜end▁of▁sentence｜>",),
    tool_call_dialect_name="deepseek-v41-dsml",
    tool_response_open="<tool_result>",
    tool_response_close="</tool_result>",
    thinking_open="<think>",
    thinking_close="</think>",
    thinking_generation_prefix="<think>",
    disabled_thinking_suffix="</think>",
    user_message_open="<｜User｜>",
    user_message_close="<｜Assistant｜>",
    user_early_end_disabled="<｜Assistant｜></think>",
    tool_result_early_end_disabled="</tool_result><｜Assistant｜></think>",
    cot_close_after_newline="</think>",
    cot_close_after_text="</think>",
    natural_tool_call_probe_prefix="\n\n<｜DSML｜ calls>\n",
    forced_rationale_header_after_tool_name=(
        '\">\n<｜DSML｜ parameter name="rationales" string="true">'
    ),
    forced_rationale_closing_parts=(
        "</｜DSML｜ parameter>",
        "</｜DSML｜ invoke>",
        "</｜DSML｜ calls>",
    ),
), thinking_template_argument="thinking",
   minimal_reasoning_effort="low", maximal_reasoning_effort="max")

GEMMA4_CODEC = _codec(ModelFamilySpec(
    name="gemma4",
    generation_stop_texts=("<eos>", "<turn|>", "<|tool_response>"),
    tool_call_dialect_name="gemma4-native",
    tool_response_open='{value:<|"|>',
    tool_response_close='<|"|>}<tool_response|>',
    thinking_open="<|channel>thought\n",
    thinking_close="\n<channel|>",
    thinking_generation_prefix="<|channel>thought\n",
    disabled_thinking_suffix="<|channel>thought\n<channel|>",
    user_message_open="<|turn>user\n",
    user_message_close="<turn|>",
    user_early_end_disabled=(
        "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    ),
    tool_result_early_end_disabled='<|"|>}<tool_response|>',
    cot_close_after_newline="<channel|>",
    cot_close_after_text="\n<channel|>",
    natural_tool_call_probe_prefix="<|tool_call>call:",
    forced_rationale_header_after_tool_name='{rationales:<|"|>',
    forced_rationale_closing_parts=('<|"|>', "}", "<tool_call|>"),
), thinking_template_argument="enable_thinking",
   maximal_effort_optional=True)

GLM5_CODEC = _codec(ModelFamilySpec(
    name="glm5.3",
    generation_stop_texts=("<|endoftext|>", "<|user|>", "<|observation|>"),
    tool_call_dialect_name="glm5-native",
    tool_response_open="<tool_response>",
    tool_response_close="</tool_response>",
    thinking_open="<think>",
    thinking_close="</think>",
    thinking_generation_prefix="<think>",
    disabled_thinking_suffix="",
    user_message_open="<|user|>",
    user_message_close="<|assistant|>",
    user_early_end_disabled="<|assistant|><think>",
    tool_result_early_end_disabled="</tool_response><|assistant|><think>",
    cot_close_after_newline="</think>",
    cot_close_after_text="</think>",
    natural_tool_call_probe_prefix="<tool_call>",
    forced_rationale_header_after_tool_name=(
        "<arg_key>rationales</arg_key><arg_value>"
    ),
    forced_rationale_closing_parts=("</arg_value>", "</tool_call>"),
), thinking_template_argument=None,
   minimal_reasoning_effort="low", maximal_reasoning_effort="max")

GPT_OSS_CODEC = _codec(ModelFamilySpec(
    name="gpt-oss",
    generation_stop_texts=("<|return|>", "<|endoftext|>", "<|call|>"),
    tool_call_dialect_name="gpt-oss-harmony",
    tool_response_open='<|channel|>commentary<|message|>"',
    tool_response_close='"<|end|>',
    thinking_open="<|channel|>analysis<|message|>",
    thinking_close="<|end|>",
    thinking_generation_prefix="<|channel|>analysis<|message|>",
    disabled_thinking_suffix="",
    user_message_open="<|start|>user<|message|>",
    user_message_close="<|end|>",
    user_early_end_disabled="<|end|><|start|>assistant",
    tool_result_early_end_disabled='"<|end|><|start|>assistant',
    cot_close_after_newline="<|end|><|start|>assistant",
    cot_close_after_text="<|end|><|start|>assistant",
    natural_tool_call_probe_prefix=" to=functions.",
    forced_rationale_header_after_tool_name=(
        '<|channel|>commentary json<|message|>{"rationales": "'
    ),
    forced_rationale_closing_parts=('"', "}", "<|call|>"),
    forced_rationale_encoding="json-string",
), thinking_template_argument=None, history_reasoning_field="thinking",
   minimal_reasoning_effort="low", maximal_reasoning_effort="high",
   omit_null_assistant_content=True)

QWEN_CODECS = {
    name: _codec(
        spec, thinking_template_argument="enable_thinking", developer_role="system",
        minimal_effort_optional=(name == "qwen3.5"),
        maximal_effort_optional=(name == "qwen3.5"),
        **(
            {"minimal_reasoning_effort": "low", "maximal_reasoning_effort": "xhigh"}
            if name in {"qwen3.8", "qwen3.8-flash-next", "qwen3.8-obliterated", "qwen4"}
            else {}
        ),
    )
    for name, spec in QWEN_SPECS.items()
}
