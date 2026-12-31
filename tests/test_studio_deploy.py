"""Exercise the deployment form's edit rules without a browser or a native engine."""
from pathlib import Path
import shutil
import subprocess
import unittest


@unittest.skipUnless(shutil.which("node"), "requires Node.js")
class StudioDeployTest(unittest.TestCase):
    def test_editing_a_recommendation(self):
        subprocess.run(["node", "-"], cwd=Path(__file__).resolve().parents[1] / "studio",
                       check=True, encoding="utf-8", input=r"""
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {runInThisContext} = require('node:vm');
runInThisContext('const hardware = {};');
for (const name of ['prefill.js','inference.js','deploy.js'])
    runInThisContext(readFileSync(name,'utf8'),{filename:name});

const mapped = {
    weights:'a.gguf', gpus:[{gpu:0,vram_mib:10240}], cores:8, parallel:1, kv_pool_tokens:0,
    context:8192, port:0, max_tokens:512, codec_policy:'mapped',
    inference:{model_id:'qwen4-35b-a3b',cpu_experts:4,mtp:'2',lookup:0}
};
const pair = {...mapped,parallel:2,codec_policy:'elastic',inference:{...mapped.inference,mtp:'0'}};
function edit(before,changes) {
    const draft = JSON.parse(JSON.stringify({...before,...changes}));
    const note = inference.adapt(draft,before,[]);
    assert.notEqual(deploy.configKey(draft),deploy.configKey(before));
    return {draft,note};
}
for (const config of [mapped,pair,{...mapped,codec_policy:'phase',inference:{}}]) {
    for (const change of [{port:9876},{max_tokens:768},{cores:6},{gpus:[{gpu:0,vram_mib:9216}]}]) {
        const {draft,note} = edit(config,change);
        assert.equal(note,'');
        assert.deepEqual(draft,{...config,...change});
    }
}
const low = edit(mapped,{cores:3});
assert.match(low.note,/CPU/);
assert.equal(low.draft.codec_policy,'mapped');
assert.deepEqual(low.draft.inference,{model_id:mapped.inference.model_id,mtp:'2',lookup:0});
for (const [config,change] of [[mapped,{parallel:2}],[mapped,{gpus:[{gpu:1,vram_mib:10240}]}],
                               [pair,{kv_pool_tokens:8192}],[pair,{cores:3}]]) {
    const {draft,note} = edit(config,change);
    assert.match(note,/CPU/);
    assert.equal(draft.codec_policy,'baseline');
    assert.equal(draft.inference.cpu_experts,undefined);
    assert.equal(draft.inference.mtp,config.inference.mtp);
}
const other = edit(mapped,{weights:'b.gguf'});
assert.equal(other.draft.codec_policy,'baseline');
assert.deepEqual(other.draft.inference,{});
""")
