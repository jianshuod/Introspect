"""LFM2 keeps its native JSON action protocol and exposes reasoning separately."""
from tracex.convert import message_list, tool_definitions
from tracex.reasoning import extract_reasoning

HF_REPO_ID = 'gyung/LFM2-Terminal-SFT-Processed'


def convert(row):
    return {'messages': [extract_reasoning(m) for m in message_list(row)],
            'tools': tool_definitions(row)}
