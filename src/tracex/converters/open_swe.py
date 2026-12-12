"""Open-SWE already has OpenAI messages; decode its JSON-encoded tool schemas."""

HF_REPO_ID = 'nvidia/Open-SWE-Traces'


def convert(row):
    from tracex.convert import tool_definitions

    messages = [dict(message) for message in row['messages']]
    for message in messages:
        if 'reasoning' in message and 'reasoning_content' not in message:
            message['reasoning_content'] = message.pop('reasoning')
    return {'messages': messages, 'tools': tool_definitions(row)}
