"""OpenAI trace protocol, normalization, streaming I/O and replay."""

from .convert import convert, message_list, request_data, tool_definitions, tool_pairing_error
from .protocol import Message, Tool, ToolCall, Trace
