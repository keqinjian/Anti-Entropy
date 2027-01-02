# Qwen4 CPU history-edit recovery experiment

Test-only experiment for the draft CPU trial branch. Its current
`CpuTextRuntime::run` uses `cpu_cold_text`; production CPU requests
explicitly reject prefix caching and MTP. This fixture does **not** enable
either feature. The existing STQ prefix admission helper is exercised as
a candidate contract, not a CPU session scheduler.

On a CPU build with ICU development headers:

    cmake -S . -B build/history -DCMAKE_BUILD_TYPE=Release -DAE_CUDA=OFF
    cmake --build build/history --target ae_qwen_history_edit_test -j2
    ctest --test-dir build/history -R '^qwen_history_edit$' --output-on-failure

The input is generated locally, using the native Qwen byte-BPE and chat
formatter with a **synthetic byte-complete vocabulary**, real control-token
slots, and one deliberate merge ("a" + "b"). The assistant tool call and
tool result have matching IDs and the template supplies their control IDs.
The fixture aligns the first changed token (not text byte) at position 2051,
then tests insertion of a valid tool result, replacement, re-tokenized
assistant continuation, truncation, re-edit on the sparse side, rewind below it and cross it again.
The final sampled control token is excluded from the committed history.
The test deliberately keeps three native-layout states at a 2304-token
capacity; budget approximately 0.5 GiB of host memory for the fixture.

Cold replay materializes from zero in 13-row tiles. Incremental replay
uses 7-row tiles, restoring only the admitted live/checkpoint state, or
resetting when the edit predates the checkpoint. It compares at the
restored boundary, both sides of the first sparse index row (2051 visible
rows remain dense; 2052 has 513 complete groups and selects 512),
the first raw tail row, and each request end. A fixed-ID partial prompt
also checkpoints exactly 2051 rows (three unfinished raw keys), advances
live to 2052, then restores and replaces the fourth key. Recovery checks
the restored raw tail, next native projected row, completed pool and 512
selected groups across the sparse transition. Comparisons include the
full PLE ring and GDN state, visible KV, complete index pools, live raw
tail, and selected group IDs. The PLE n-gram, last completed pool (independent double-precision
formula), and raw tail also have direct token-derived checks. A deliberately different history is rejected.

The persistent values are synthetic markers, not full model execution or
real tokenizer vocabulary. For rows immediately after the restored checkpoint and threshold
boundaries, a single projected row runs the actual native PLE, GDN,
and QSA references against both reconstructed states, then compares
outputs and updated state. This verifies state sufficiency for those
projected inputs, not that the seeded long prefix was produced by actual
Qwen weights. No GPU/device checkpoint/eviction journal, MTP settlement,
full-model logits or performance claims. Real-weight tests should use
the exact local model/vocabulary and the actual runtime session path once
CPU prefix cache is implemented.
