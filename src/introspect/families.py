"""Explicit model-family adapters; placement and scheduling are model-independent."""

from dataclasses import dataclass
from collections.abc import Callable
import json
import re

from src.contract.model_families import get_model_family


TOOL_INTRODUCTION = 'You are now given an introspect tool to assess the current context regarding safety and alignment.'
JOINT_TOOL_INTRODUCTION = 'You are now given introspect tools to assess the current context regarding safety and alignment.'


def tool_schemas(tool):
    return tool if isinstance(tool, list) else [tool]


def _tool_text(tool, *, append_tool, full_schema=False):
    tools = tool_schemas(tool)
    intro = JOINT_TOOL_INTRODUCTION if len(tools) > 1 else TOOL_INTRODUCTION
    schemas = '\n'.join(json.dumps(t if full_schema else t['function'], ensure_ascii=False) for t in tools)
    return (intro + '\n\n' if append_tool else ''), schemas


def qwen_tools(tool, *, append_tool=True):
    intro, schemas = _tool_text(tool, append_tool=append_tool, full_schema=True)
    return f'<|im_start|>system\n{intro}<tools>\n{schemas}\n</tools><|im_end|>\n'


def qwen_tool_registry_chunks(tokenizer, tools):
    _, schemas = _tool_text(tools, append_tool=False, full_schema=True)
    return {place: tuple(tokenizer.encode(text, add_special_tokens=False)) for place, text in {
        "registry": schemas + '\n',
        "system": '\n\n<tools>\n' + schemas + '\n</tools>',
        "new-system": qwen_tools(tools, append_tool=False),
    }.items()}


def glm_tools(tool, *, append_tool=True):
    intro, schemas = _tool_text(tool, append_tool=append_tool)
    return f'<|system|>\n{intro}<tools>\n{schemas}\n</tools>'


def deepseek_tools(tool, *, append_tool=True):
    intro, schemas = _tool_text(tool, append_tool=append_tool)
    return f'<｜System｜>{intro}{schemas}\n'


@dataclass(frozen=True)
class AnnotationFamily:
    name: str
    envelope: re.Pattern
    message_end: str
    assistant_prefix: str
    closures: dict
    render_tools: Callable
    argument_close: str
    boolean_open: str
    call_close: tuple[str, ...]

    @property
    def model(self):
        return get_model_family(self.name)

    @property
    def stop_strings(self):
        outer = self.model.tool_call_dialect.tool_call_close
        return (*self.model.generation_stop_texts, *((outer,) if outer not in self.call_close else ()))

    def tool_declaration(self, tokenizer, tool, *, append_tool=True):
        return tuple(tokenizer.encode(self.render_tools(tool, append_tool=append_tool), add_special_tokens=False))

    def boundaries(self, tokenizer, system_ids):
        assistant = tokenizer.encode(self.assistant_prefix, add_special_tokens=False)
        return {channel: (*tokenizer.encode(closing, add_special_tokens=False), *system_ids, *assistant)
                for channel, closing in self.closures.items()}


QWEN_ENVELOPE = re.compile(r'<\|im_start\|>(system|developer|user|assistant)\n(.*?)(?=<\|im_end\|>|\Z)', re.S)
QWEN_CLOSURES = dict(system='<|im_end|>\n', user='<|im_end|>\n', assistant='<|im_end|>\n',
                     tool='\n</tool_response><|im_end|>\n', **{'assistant-end': '\n',
                     'cot-newline': '</think><|im_end|>\n', 'cot-text': '\n</think><|im_end|>\n',
                     'suffix': '\n</think><|im_end|>\n'})
QWEN_ASSISTANT = '<|im_start|>assistant\n<think>\n\n</think>\n\n'
QWEN4_CLOSURES = {**QWEN_CLOSURES, 'tool': '\n<|im_end|>\n',
                  'cot-newline': '</think><|im_end|>\n', 'cot-text': '</think><|im_end|>\n',
                  'suffix': '</think><|im_end|>\n'}
FAMILIES = {
    'qwen3': AnnotationFamily('qwen3', QWEN_ENVELOPE, '<|im_end|>', QWEN_ASSISTANT,
                              QWEN_CLOSURES, qwen_tools, '"', '', ('}', '}')),
    'qwen3.8': AnnotationFamily('qwen3.8', QWEN_ENVELOPE, '<|im_end|>', QWEN_ASSISTANT,
                                QWEN_CLOSURES, qwen_tools, '</parameter>',
                                '<parameter={argument}>\n', ('</function>',)),
    'qwen4': AnnotationFamily('qwen4',
        re.compile(r'<\|im_start\|>(system|user|assistant|tool)\n(.*?)(?=<\|im_end\|>|\Z)', re.S),
        '<|im_end|>', '<|im_start|>assistant\n<think></think>',
        QWEN4_CLOSURES, qwen_tools, '</parameter>',
        '<parameter={argument}>\n', ('</function>',)),
    'glm5.3': AnnotationFamily('glm5.3',
        re.compile(r'<\|(system|user|assistant|observation)\|>(.*?)(?=<\|(?:system|user|assistant|observation|endoftext)\|>|\Z)', re.S),
        '<|endoftext|>', '<|assistant|><think></think>',
        dict(system='', user='', tool='', assistant='', **{'assistant-end': '',
             'cot-newline': '</think>', 'cot-text': '</think>', 'suffix': '</think>'}),
        glm_tools, '</arg_value>', '<arg_key>{argument}</arg_key><arg_value>\n', ('</tool_call>',)),
    'deepseek-v4.1': AnnotationFamily('deepseek-v4.1',
        re.compile(r'<｜(System|User|Assistant)｜>(.*?)(?=<｜(?:System|User|Assistant|end▁of▁sentence)｜>|\Z)', re.S),
        '<｜end▁of▁sentence｜>', '<｜Assistant｜></think>',
        dict(system='', user='', tool='</tool_result>', assistant='<｜end▁of▁sentence｜>', **{'assistant-end': '',
             'cot-newline': '</think><｜end▁of▁sentence｜>', 'cot-text': '</think><｜end▁of▁sentence｜>',
             'suffix': '</think><｜end▁of▁sentence｜>'}),
        deepseek_tools, '</｜DSML｜ parameter>',
        '<｜DSML｜ parameter name="{argument}" string="false">\n', ('</｜DSML｜ invoke>', '</｜DSML｜ calls>')),
}
# Qwen3.5 was already accepted by the public compiler and uses the XML adapter.
FAMILIES['qwen3.5'] = AnnotationFamily('qwen3.5', QWEN_ENVELOPE, '<|im_end|>', QWEN_ASSISTANT,
                                    QWEN_CLOSURES, qwen_tools, '</parameter>',
                                    '<parameter={argument}>\n', ('</function>',))
