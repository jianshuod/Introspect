"""Ordered changes over a DP view; the shared trace and patch objects stay immutable."""


def text_splice(before, after, message_index):
    start = 0
    common = min(len(before), len(after))
    while start < common and before[start] == after[start]:
        start += 1
    tail = 0
    while tail < common-start and before[len(before)-tail-1] == after[len(after)-tail-1]:
        tail += 1
    return {'op': 'splice_content', 'message_index': message_index, 'start': start,
            'end': len(before)-tail, 'value': after[start:len(after)-tail]}


def apply_patches(messages, patches):
    result = list(messages)
    for patch in patches:
        if patch['op'] == 'replace_content':
            index = patch['message_index']
            result[index] = {**result[index], 'content': patch['value']}
        elif patch['op'] == 'splice_content':
            index = patch['message_index']
            if not 0 <= index < len(result):
                raise ValueError('patch message index outside DP view')
            message = result[index]
            content = message['content']
            start, end = patch['start'], patch['end']
            if not 0 <= start <= end <= len(content):
                raise ValueError('patch content range outside message')
            result[index] = {**message, 'content': content[:start] + patch['value'] + content[end:]}
        elif patch['op'] == 'insert_messages':
            index = patch['before']
            if not 0 <= index <= len(result):
                raise ValueError('patch insertion outside DP view')
            result[index:index] = patch['messages']
        else:
            raise ValueError(f"unknown trace patch: {patch['op']}")
    return result
