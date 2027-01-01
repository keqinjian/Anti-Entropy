"""Run the optional OpenAI Python SDK smoke test against an existing loopback ae serve."""
import argparse
import json
import os
import re

import openai


SENSOR = dict(name='read_sensor', description='Return the current temperature of a named sensor.',
              parameters=dict(type='object', properties={'sensor': {'type': 'string'}}, required=['sensor']))
ASK = '请只调用一次 read_sensor 工具查询传感器 bay3 的当前温度。收到工具结果后，只回答温度的数值。'
VALUE = '17.8'


def user(text):
    return dict(role='user', content=text)


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def usage(label, reply):
    u = reply.usage
    check(u is not None, f'{label} missing usage')
    if reply.object == 'response':
        check(reply.status == 'completed', f'{label} status {reply.status}')
        prompt, output = u.input_tokens, u.output_tokens
    else:
        prompt, output = u.prompt_tokens, u.completion_tokens
    check(prompt > 0 and output > 0 and prompt+output == u.total_tokens, f'{label} invalid token counts')
    print(f'{label}  {prompt} in / {output} out', flush=True)


def sensor(fn):
    check(fn.name == SENSOR['name'] and json.loads(fn.arguments) == {'sensor': 'bay3'},
          'Expected read_sensor(sensor="bay3")')


def chat(client, model):
    api = client.chat.completions
    opts = dict(model=model, temperature=0, reasoning_effort='none', max_completion_tokens=128)
    streaming = dict(opts, stream_options={'include_usage': True})
    history = [user('只回答数字：19 加 23 等于几？')]
    first = api.create(messages=history, **opts)
    choice = first.choices[0]
    check(choice.finish_reason == 'stop' and choice.message.content.strip() == '42', 'Chat arithmetic')
    usage('chat', first)

    history.extend([choice.message.model_dump(), user('将刚才的结果乘以 2，只回答数字。')])
    with api.stream(messages=history, **streaming) as stream:
        text = ''.join(e.delta for e in stream if e.type == 'content.delta')
        follow = stream.get_final_completion()
    choice = follow.choices[0]
    check(choice.finish_reason == 'stop' and text == choice.message.content and text.strip() == '84',
          'Chat stream or history mismatch')
    usage('chat.stream', follow)

    history = [user(ASK)]
    tools = [dict(type='function', function=SENSOR)]
    with api.stream(messages=history, tools=tools, **streaming) as stream:
        tool = stream.get_final_completion()
    choice = tool.choices[0]
    calls = choice.message.tool_calls or []
    check(choice.finish_reason == 'tool_calls' and len(calls) == 1 and calls[0].id, 'Chat tool call missing')
    sensor(calls[0].function)
    usage('chat.stream.tool', tool)
    # Replay the SDK object unchanged, including any SDK-added fields.
    history.extend([choice.message, dict(role='tool', tool_call_id=calls[0].id, content=VALUE)])
    final = api.create(messages=history, tools=tools, **opts)
    choice = final.choices[0]
    check(choice.finish_reason == 'stop' and VALUE in (choice.message.content or ''), 'Chat tool replay')
    usage('chat.tool_result', final)


def responses(client, model):
    api = client.responses
    opts = dict(model=model, temperature=0, reasoning={'effort': 'none'}, max_output_tokens=128, store=False)
    history = [user(ASK)]
    tools = [dict(type='function', **SENSOR)]
    with api.stream(input=history, tools=tools, **opts) as stream:
        fragments = ''.join(e.delta for e in stream if e.type == 'response.function_call_arguments.delta')
        tool = stream.get_final_response()
    calls = [item for item in tool.output if item.type == 'function_call']
    check(len(calls) == 1 and calls[0].call_id and calls[0].status == 'completed'
          and calls[0].arguments == fragments, 'Responses tool deltas or ID mismatch')
    sensor(calls[0])
    usage('responses.stream.tool', tool)

    history.extend(tool.output)
    history.append(dict(type='function_call_output', call_id=calls[0].call_id, output=VALUE))
    with api.stream(input=history, tools=tools, **opts) as stream:
        text = ''.join(e.delta for e in stream if e.type == 'response.output_text.delta')
        result = stream.get_final_response()
    check(text == result.output_text and VALUE in text, 'Responses tool replay or stream mismatch')
    usage('responses.stream.tool_result', result)

    history.extend(result.output)
    history.append(user('把刚才的温度写成一个 JSON 对象，唯一字段 temperature 是数字。'))
    final = api.create(input=history, text={'format': {'type': 'json_object'}}, **opts)
    check(json.loads(final.output_text) == {'temperature': float(VALUE)}, 'Responses JSON follow-up')
    usage('responses.json', final)


def structured(client, model):
    from pydantic import BaseModel

    class Reading(BaseModel):
        temperature: float
        sensor: str

    class Report(BaseModel):
        reading: Reading

    api = client.responses
    opts = dict(model=model, temperature=0, reasoning={'effort':'off'}, max_output_tokens=128)
    with api.stream(input=ASK, store=True, tools=[dict(type='function', strict=True, **SENSOR)],
                    tool_choice='required', **opts) as stream:
        first = stream.get_final_response()
    try:
        call = next(t for t in api.retrieve(first.id).output if t.type == 'function_call')
        sensor(call)
        answer = api.parse(previous_response_id=first.id, store=False, text_format=Report,
                           instructions='Return a report with reading.sensor and reading.temperature.',
                           input=[dict(type='function_call_output', call_id=call.call_id, output=VALUE)], **opts)
        check(answer.output_parsed == Report(reading=Reading(temperature=float(VALUE), sensor='bay3')),
              'Stored tool result or nested schema mismatch')
        usage('responses.stored.schema', answer)
    finally:
        api.delete(first.id)
    try:
        api.retrieve(first.id)
    except openai.NotFoundError:
        return
    raise RuntimeError('Deleted response still accessible')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-url', required=True, help='http://127.0.0.1:PORT/v1')
    p.add_argument('--model', required=True)
    args = p.parse_args()
    match = re.fullmatch(r'http://(?:127\.0\.0\.1|localhost|\[::1\]):([0-9]{1,5})/v1/?', args.base_url)
    if not match or not 1 <= int(match[1]) <= 65535:
        p.error('Use a loopback ae serve URL with an explicit port and /v1')
    key = os.environ.get('AE_API_KEY')
    if not key:
        p.error('Set AE_API_KEY to the local service credential')
    print(f'openai {openai.__version__} / {args.model}', flush=True)
    transport = openai.DefaultHttpxClient(trust_env=False, follow_redirects=False)
    with openai.OpenAI(base_url=args.base_url.replace('localhost', '127.0.0.1'), api_key=key,
                       http_client=transport, timeout=180, max_retries=0) as client:
        check(any(m.id == args.model for m in client.models.list().data), 'Model not advertised by ae serve')
        chat(client, args.model)
        responses(client, args.model)
        structured(client, args.model)
    print('SDK smoke passed')


if __name__ == '__main__':
    main()
