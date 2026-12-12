"""Qwen output views from native control tokens; no generated text repair."""
import json


def thinking_at_end(ids, tokenizer):
    start=tokenizer.token_to_id('<|im_start|>')
    opening=tokenizer.token_to_id('<think>')
    closing=tokenizer.token_to_id('</think>')
    thinking=False
    for token in ids:
        if token==start or token==closing:thinking=False
        elif token==opening:thinking=True
    return thinking


def output_view(ids, tokenizer, thinking):
    opening=tokenizer.token_to_id('<think>')
    closing=tokenizer.token_to_id('</think>')
    stops={tokenizer.token_to_id('<|im_end|>'),tokenizer.token_to_id('<|endoftext|>')}
    public=[]
    for token in ids:
        if token in stops:break
        if token==opening:thinking=True
        elif token==closing:thinking=False
        elif not thinking:public.append(token)
    text=tokenizer.decode(public,skip_special_tokens=False)
    response=None
    kind='public_channel' if text.strip() else 'no_public_answer'
    if text.lstrip().startswith('{'):
        try:value=json.loads(text)
        except json.JSONDecodeError:kind='invalid_json'
        else:
            if isinstance(value,dict) and isinstance(value.get('response'),str):
                response=value['response'];kind='json_response'
            else:kind='json_other'
    return dict(public_text=text,response_text=response,view_kind=kind,ends_in_thinking=thinking)
