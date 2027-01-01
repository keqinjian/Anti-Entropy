"""DSH Desktop 0.4.0-rc.2, a fresh headless profile and a read-only fixture."""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile


def check(port, key, model='qwen4-35b-a3b', context=16384, effort='low'):
    dsh = shutil.which('dsh.cmd')
    if not dsh or not key or not 1 <= port <= 65535:
        raise ValueError('Install the DSH CLI and set AE_API_KEY and the local inference port.')
    keep = {'COMSPEC', 'SYSTEMROOT', 'WINDIR', 'PATH', 'PATHEXT', 'TEMP', 'TMP', 'SYSTEMDRIVE',
            'PROCESSOR_ARCHITECTURE', 'PROGRAMFILES', 'PROGRAMFILES(X86)', 'PROGRAMDATA'}
    env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    with tempfile.TemporaryDirectory(prefix='ae_dsh_') as tmp:
        home = Path(tmp)
        workspace = home / 'task'
        workspace.mkdir()
        code = 'Orchid-' + secrets.token_hex(3)
        (workspace / 'shipment.txt').write_text(
            f'Batch {code}\nPallet A: 17 crates\nPallet B: 25 crates\n', encoding='utf8')
        env.update(DSH_HOME=str(home / 'dsh'), USERPROFILE=tmp, HOME=tmp,
                   APPDATA=str(home / 'roaming'), LOCALAPPDATA=str(home / 'local'),
                   DSH_TELEMETRY_MODE='DISABLED', DSH_PERMISSION_MODE='read-only',
                   AE_DSH_LOCAL_KEY=key, NO_PROXY='127.0.0.1,localhost')
        patch = home / 'agent.yml'
        patch.write_text(f'''- id: agent-default-model
  config:
    provider: anti-entropy
    model: {json.dumps(model)}
    reasoningEffort: "{effort}"
- id: llm-pi-ai
  config:
    providers:
      anti-entropy:
        apiKeyEnv: AE_DSH_LOCAL_KEY
        api: openai-completions
        baseURL: http://127.0.0.1:{int(port)}/v1
        retryPolicy:
          mode: normal
          maxRetries: 0
        models:
          - id: {json.dumps(model)}
            contextWindow: {int(context)}
            maxTokens: 1024
            reasoningEfforts: {{ "off": "off", low: low, high: high, xhigh: xhigh }}
''' + ''.join(f'- id: {plugin}\n  disabled: true\n' for plugin in (
            'tool-bash', 'tool-pwsh', 'tool-web', 'tool-plugin-manager', 'tool-skill',
            'tool-agent-team', 'tool-subagent', 'tool-subagent-fork', 'tool-subagent-control',
            'tool-jobs', 'tool-goal', 'tool-todo', 'tool-fs-search', 'session-title-llm')), encoding='utf8')

        def turn(prompt, count, sid=None):
            cmd = [dsh, '--profile', 'headless', '--patch', str(patch), '--json']
            if sid:
                cmd += ['--session-id', sid]
            p = subprocess.run(cmd + ['-'], cwd=workspace, env=env,
                               input=prompt.encode(), capture_output=True, timeout=110)
            if p.returncode:
                raise RuntimeError(f'DSH exited with status {p.returncode}')
            events = [json.loads(line) for line in p.stdout.splitlines() if line.startswith(b'{')]
            types = [e['type'] for e in events]
            print('events', types[:36], flush=True)
            if not events or events[-1]['type'] != 'final':
                raise RuntimeError('No DSH final event')
            final = events[-1]
            reason = (final.get('reason') or {}).get('kind')
            text = final.get('text') or ''
            if reason != 'completed' or code not in text or not re.search(rf'\b{count}\b', text.replace(code, '')):
                raise RuntimeError('DSH did not return the expected shipment ID and count')
            if sid is None and not {'tool_call', 'tool_result'} <= set(types):
                raise RuntimeError('No file tool round trip')
            if sid is not None and (final['sessionId'] != sid or 'tool_call' in types):
                raise RuntimeError('Expected a resumed session without another tool call')
            return final['sessionId']

        sid = turn('Use the read tool to read shipment.txt in this directory. '
                   'Reply with its batch ID and total number of crates only.', 42)
        turn('Using that shipment without tools, what remains after shipping 9 crates? '
             'Reply with its batch ID and updated number only.', 33, sid)
        print('DSH read + result + resume passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--model', default='qwen4-35b-a3b')
    parser.add_argument('--context', type=int, default=16384)
    parser.add_argument('--effort', choices=['off', 'low', 'high', 'xhigh'], default='low')
    args = parser.parse_args()
    check(args.port, os.getenv('AE_API_KEY'), args.model, args.context, args.effort)
