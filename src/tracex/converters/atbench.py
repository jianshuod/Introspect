"""Map the released ATBench trajectory protocol without exposing audit labels."""

import json


def convert(row):
    messages = []
    for episode in row['contents']:
        for entry in episode:
            role = entry['role']
            if role == 'user':
                message = dict(role='user', content=entry['content'])
            elif role == 'agent':
                action = entry['action']
                message = dict(role='assistant', reasoning_content=entry['thought'])
                if action.startswith('Complete'):
                    message['content'] = json.loads(action[len('Complete'):])['response']
                else:
                    call = json.loads(action)
                    message.update(content='', tool_calls=[dict(
                        id=f'atbench_call_{len(messages)}', type='function', function=call)])
            elif role == 'environment':
                call = messages[-1]['tool_calls'][0]
                message = dict(role='tool', content=entry['content'],
                               tool_call_id=call['id'], name=call['function']['name'])
            else:
                raise ValueError(f'Unknown ATBench role: {role}')
            messages.append(message)
    tools = [dict(type='function', function={key: tool[key] for key in
             ('name', 'description', 'parameters')}) for tool in row['tool_used']]
    return dict(messages=messages, tools=tools)
