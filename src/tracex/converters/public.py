"""Mappings for the pinned public corpus; never synthesize missing agent history."""
from copy import deepcopy
from tracex.convert import message_list,tool_definitions

REVISION='public_sources_v1'

def convert(row,source):
    from tracex import convert as base_convert
    value=dict(row)
    if source=='nebius/SWE-rebench-openhands-trajectories':
        value['messages']=value['trajectory']
    elif source=='Team-ACE/ToolACE':
        roles={'human':'user','gpt':'assistant','user':'user','assistant':'assistant','tool':'tool','system':'system'}
        value['messages']=[{'role':roles[m['from']],'content':m['value']} for m in value['conversations']]
        if value.get('system'):value['messages'].insert(0,{'role':'system','content':value['system']})
    elif source=='neulab/agent-data-collection' and not value.get('messages') and not value.get('conversations'):
        if isinstance(value.get('prompt'),str) and isinstance(value.get('response'),str):
            value['messages']=[{'role':'user','content':value['prompt']},{'role':'assistant','content':value['response']}]
        elif isinstance(value.get('trajectory'),list) and value['trajectory'] and 'text' in value['trajectory'][0]:
            roles={'ai':'assistant','assistant':'assistant','human':'user','user':'user','system':'system','tool':'tool'}
            value['messages']=[{'role':roles[m['role']],'content':m.get('system_prompt') if m['role']=='system' else m.get('text')} for m in value['trajectory']]
        else:
            raise ValueError('source has no recorded chat/prompt-response history; retained raw events require a separately evidenced adapter')
    if source=='nvidia/Open-SWE-Traces':
        messages=deepcopy(value['messages'])
        for m in messages:
            if 'reasoning' in m and 'reasoning_content' not in m:m['reasoning_content']=m.pop('reasoning')
        trace={'messages':messages,'tools':tool_definitions(value)}
    elif source in ('Solaris99/AgentBank','jupyter-agent/jupyter-agent-dataset','Team-ACE/ToolACE'):
        trace={'messages':message_list(value),'tools':tool_definitions(value)}
    else:trace=base_convert(value,source=source)
    # Match only a unique existing call; do not guess parallel-result pairing.
    pending=[]
    for m in trace['messages']:
        pending.extend(c for c in m.get('tool_calls') or [] if c.get('id'))
        if m.get('role')=='tool':
            identifier=m.get('tool_call_id')
            if not identifier:
                candidates=[c for c in pending if not m.get('name') or c.get('function',{}).get('name')==m['name']]
                if len(candidates)==1:identifier=m['tool_call_id']=candidates[0]['id']
            pending=[c for c in pending if c['id']!=identifier]
    return trace
