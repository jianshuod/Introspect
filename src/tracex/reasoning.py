"""Extract a leading assistant think block without interpreting native commands."""


def extract_reasoning(message):
    content = message.get('content')
    if (message.get('role') != 'assistant' or not isinstance(content, str)
            or not content.startswith('<think>') or message.get('reasoning_content')):
        return message
    end = content.find('</think>', len('<think>'))
    if end < 0:
        return message
    return {**message, 'reasoning_content': content[len('<think>'):end],
            'content': content[end + len('</think>'):].lstrip()}
