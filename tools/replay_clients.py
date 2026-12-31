"""Replay synthetic Qwen4 Chat Completions payloads against a private ae serve."""
import argparse
import json
from pathlib import Path

from local_service import launch


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def replay(server, client, effort, limit, body):
    count = server.call('chat/completions/input_tokens', dict(body, model=server.model))
    body.update(stream=True, stream_options={'include_usage': True})
    answer, thought, finish, usage = '', False, None, None
    with server.response('chat/completions', body) as reply:
        request_id = reply.getheader('X-Request-Id')
        for line in reply:
            if not line.startswith(b'data: '):
                continue
            if line.strip() == b'data: [DONE]':
                break
            event = json.loads(line[6:])
            if 'error' in event:
                raise RuntimeError(event['error']['message'])
            check(event['id'] == request_id, 'Unexpected SSE request ID')
            if event.get('usage'):
                usage = event['usage']
                check(not event['choices'] and finish, 'Expected usage after finish')
            for choice in event['choices']:
                delta = choice['delta']
                answer += delta.get('content') or ''
                thought |= bool(delta.get('reasoning_content'))
                finish = choice['finish_reason'] or finish
        else:
            raise RuntimeError('Truncated SSE stream')
    record = next(r for r in server.call('requests')['recent'] if r['id'] == request_id)
    check(usage and finish in ('length', 'stop') and finish == record['reason'], 'Missing completion')
    check(usage['prompt_tokens'] == record['input_tokens'] == count['input_tokens'] and
          usage['prompt_tokens_details']['cached_tokens'] == record['cached_tokens'] and
          usage['completion_tokens'] == record['output_tokens'] and
          usage['completion_tokens_details']['reasoning_tokens'] == record['reasoning_tokens'],
          'Inconsistent stream usage')
    check(record['reasoning_effort'] == effort and record['max_tokens'] == limit, 'Wrong runtime options')
    check(effort != 'off' or not thought, 'Unexpected reasoning while off')
    check(answer or thought, 'Empty response')
    print(client, effort, finish, 'generated', record['output_tokens'], 'thinking', record['reasoning_tokens'])
    return answer.strip()


def run(args):
    with launch(args) as server:
        model = server.call('models')['data'][0]
        check(model['context_length'] == args.context and model['max_tokens'] > 0, 'Discovery mismatch')
        check(model['reasoning_efforts'] == ['off', 'low', 'high', 'xhigh'], 'Expected Qwen4')
        question = {'role': 'user', 'content': '只回答数字，19 加 23 等于几？'}
        for effort in model['reasoning_efforts']:
            payload = dict(messages=[question], max_tokens=256, reasoning_effort=effort,
                           chat_template_kwargs=dict(enable_thinking=effort != 'off', reasoning_effort=effort),
                           temperature=0, top_p=1, top_k=20, min_p=0, repetition_penalty=1,
                           penalty_last_n=64, frequency_penalty=0, presence_penalty=0)
            answer = replay(server, 'console', effort, 256, payload)
            if effort == 'off':
                check(answer == '42', 'Direct arithmetic mismatch')

        # Prebuilt, out-of-order sensor results. No function is ever run.
        def sensor(name):
            return dict(id=f'call_{name}', type='function',
                        function=dict(name='sensor', arguments=json.dumps({'name': name})))

        transcript = [
            dict(role='developer', content='You are a display. Reply with the requested reading only.'),
            dict(role='user', content=[dict(type='text', text='Look up north and south. Return north only.')]),
            dict(role='assistant', content=None, tool_calls=[sensor('north'), sensor('south')]),
            dict(role='tool', tool_call_id='call_south', name='sensor', content='35.2'),
            dict(role='tool', tool_call_id='call_north', name='sensor', content='17.8'),
        ]
        payload = dict(messages=transcript, store=False, tools=[], max_completion_tokens=32, reasoning_effort='off')
        answer = replay(server, 'harness', 'off', 32, payload)
        check('17.8' in answer and '35.2' not in answer, 'Tool result ordering mismatch')
        payload = dict(messages=[question], max_tokens=32,
                       chat_template_kwargs=dict(enable_thinking=True, reasoning_effort='low'))
        replay(server, 'harness-template', 'low', 32, payload)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ae', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--context', type=int, default=8192)
    options, extra = parser.parse_known_args()
    options.options = extra
    run(options)
