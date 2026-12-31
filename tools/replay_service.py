"""Exercise a private, ephemeral local ae serve instance on a real model."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
from local_service import launch


def run(args):
    with launch(args) as server:
        call = server.call

        def user(text):
            return {'role': 'user', 'content': text}

        def chat(history, limit=32, **options):
            return call('chat/completions', dict(messages=history, max_tokens=limit, **options))

        def check(condition, why):
            if not condition:
                raise RuntimeError(why)

        question = "只回答数字：19加23等于几？"
        messages = [user(question)]
        before = call('stats')
        size = call('responses/input_tokens', dict(model=server.model, input=question))
        check(before == call('stats'), 'input count changed service totals')
        first = chat(messages)
        answer = first['choices'][0]['message']['content']
        check(answer.strip() == '42', 'Arithmetic answer mismatch')
        again = call('responses', {'input': question, 'max_output_tokens': 16})
        check(size['input_tokens'] == again['usage']['input_tokens']
              and size['remaining_tokens'] == args.context - size['input_tokens'], 'wrong template size')
        check(any(x.get('type')=='message' and x['content'][0]['text'].strip()=='42'
                  for x in again['output']), 'Responses result mismatch')
        history = [*messages, {'role': 'assistant', 'content': answer}, user('将刚才的结果乘以2，只回答数字。')]
        events = chat(history, stream=True, stream_options={'include_usage': True})
        text = ''.join(c['delta'].get('content') or '' for e in events for c in e['choices'])
        check(text.strip() == '84', 'Multi-turn answer mismatch')
        check(events[-1]['usage']['total_tokens']>0, 'Missing stream usage')
        other = chat([user('只回答数字：100减去7等于多少？')])
        check(other['choices'][0]['message']['content'].strip()=='93', 'Unrelated prompt mismatch')
        records = call('requests')['recent'][::-1]
        if '--no-prefix-cache' not in args.options:
            check(records[1]['cached_tokens']==records[0]['input_tokens'], 'Exact prefix was recomputed')
            check(records[2]['cached_tokens']>=records[0]['input_tokens'], 'Multi-turn prefix not reused')
        check(records[3]['cached_tokens']==0, 'Unrelated prompt incorrectly reused')
        digests = {}
        if args.prompt_file:
            text = args.prompt_file.read_text(encoding='utf-8-sig')
            start = [user(text)]
            def review_turn(messages):
                result = chat(messages, args.output)
                content = result['choices'][0]['message']['content']
                digests[result['id']] = hashlib.sha256(content.encode()).hexdigest()
                return content

            reply = review_turn(start)
            addition = '\n'.join(f'node={i:04} offset=0 state=live' for i in range(75))
            start.extend([{'role': 'assistant', 'content': reply}, user(addition+'\n结合上轮，用中文总结应如何验证结果并修复潜在问题。')])
            review_turn(start)
        if args.image_file:
            mime='png' if args.image_file.suffix.lower()=='.png' else 'jpeg'
            url=f'data:image/{mime};base64,'+base64.b64encode(args.image_file.read_bytes()).decode()
            pieces=[{'type': 'image_url', 'image_url': {'url':url}},
                    {'type':'text','text':'用一句中文说明图中这篇文章讲述的历史事件，指出航天器的名称。'}]
            vision=chat([user(pieces)], limit=64)
            print('Vision:',vision['choices'][0]['message']['content'])
            check(call('requests')['recent'][0]['image_tokens']>0, 'Vision did not run')
            restored=chat(messages)
            check(restored['choices'][0]['message']['content'].strip()=='42', 'Image state escaped into text')
        if args.tools:
            tool={'type':'function','function':{'name':'read_sensor',
                  'description':'Return the current temperature for a named sensor.',
                  'parameters':{'type':'object','properties':{'sensor':{'type':'string'}},
                                'required':['sensor']}}}
            exchange=[user('请调用 read_sensor 工具查询传感器 bay3 的当前温度。只使用工具返回的数据。')]
            invocation=chat(exchange,limit=128,tools=[tool])['choices'][0]['message']
            calls=invocation.get('tool_calls',[])
            check(len(calls)==1 and calls[0]['function']['name']=='read_sensor' and
                  json.loads(calls[0]['function']['arguments'])=={'sensor':'bay3'},'Unexpected tool call')
            exchange.extend([invocation,{'role':'tool','tool_call_id':calls[0]['id'],'content':'17.8 °C'}])
            final=chat(exchange,limit=64,tools=[tool])['choices'][0]['message']['content']
            check('17.8' in final, 'Tool result not reflected in answer')
            print('read_sensor: OK')
        report = dict(startup_s=server.startup, plan=server.plan, totals=call('stats'), records=call('requests')['recent'][::-1])
        for record in report['records']:
            record.update(server.timings[record['id']])
            if record['id'] in digests:
                record['output_sha256'] = digests[record['id']]
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2),encoding='utf-8')
        print(json.dumps(report['totals']))
        for r in report['records']:
            print('input {input_tokens:6} cached {cached_tokens:6} output {output_tokens:4} '
                  'first_sample {model_first_ms:.1f}ms http_total {http_total_ms:.1f}ms pp {pp} decode {tg}'.format(
                  **r, pp=round(r['prefill_tps'], 2) if r['prefill_tps'] else '-',
                  tg=round(r['decode_tps'], 2) if r['decode_tps'] else '-'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ae', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--context', type=int, default=8192)
    p.add_argument('--output', type=int, default=128)
    p.add_argument('--image-file', type=Path)
    p.add_argument('--tools', action='store_true')
    p.add_argument('--prompt-file', type=Path)
    p.add_argument('--out', type=Path)
    options, extra = p.parse_known_args()
    options.options = extra
    run(options)
