"""Pass ordered synthetic color swatches through a real local vision reader and decoder."""
import argparse
from base64 import b64encode
import json
from pathlib import Path
import struct
import zlib

from local_service import launch


def swatch(rgb, width, height):
    def chunk(name, data):
        return struct.pack('>I', len(data)) + name + data + struct.pack('>I', zlib.crc32(name + data))

    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    rows = (b'\0' + bytes(rgb) * width) * height
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b'')
    return 'data:image/png;base64,' + b64encode(png).decode()


def run(api):
    red = swatch((255, 0, 0), 256, 128)
    blue = swatch((0, 0, 255), 128, 256)
    prompt = 'Name the two colors in order. Only two English color names, separated by a space.'
    chat = dict(role='user', content=[dict(type='image_url', image_url=dict(url=url)) for url in (red, blue)])
    chat['content'].append(dict(type='text', text=prompt))
    first = api.call('chat/completions', dict(messages=[chat], max_tokens=32, reasoning_effort='off'))
    answer = first['choices'][0]['message']['content']
    history = [dict(role='user', content=[dict(type='input_image', image_url=blue)]),
               dict(role='assistant', content='Received the first picture.'),
               dict(role='user', content=[dict(type='input_image', image_url=red), dict(type='input_text', text=prompt)])]
    second = api.call('responses', dict(input=history, max_output_tokens=32, reasoning={'effort': 'off'}))
    reverse = second['output'][-1]['content'][0]['text']
    plain = api.call('chat/completions', dict(messages=[dict(role='user', content='Answer only with 19+23 as digits.')],
                                              max_tokens=32, reasoning_effort='off'))
    text = plain['choices'][0]['message']['content']
    recent = api.call('requests')['recent'][:3]
    measurements = [{k: row[k] for k in ('image_count', 'image_tokens', 'image_ms', 'cached_tokens')}
                    for row in reversed(recent)]
    print(json.dumps(dict(chat=answer, responses=reverse, text=text, requests=measurements)))
    for response, a, b in ((answer.lower(), 'red', 'blue'), (reverse.lower(), 'blue', 'red')):
        if not 0 <= response.find(a) < response.find(b):
            raise RuntimeError('unexpected color order')
    if text.strip() != '42' or [r['image_count'] for r in measurements] != [2, 2, 0] or any(
            row['cached_tokens'] for row in recent):
        raise RuntimeError('unexpected image or prefix state')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--ae', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--context', type=int, default=8192)
    opts, tail = p.parse_known_args()
    opts.options = tail
    with launch(opts) as client:
        run(client)
