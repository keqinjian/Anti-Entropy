# Synthetic Studio v0.1 migration fixture

`first-public-snapshot.json` was generated using the historical Studio writer
from `first-public-snapshot` (`e30316b0762299e3bb359c07405759fda9355b03`).
The same generator produced identical bytes using the published
`v0.1.0-preview` (`d0ff9f51286664d5cfc8bf11f6d7dc547461bcfb`). Its SHA-256 is
`f154c4f03d0ae8abc2804313b9dddc00859bfcc78b56e7f9d9951d6ef8899f3a`.
These are pinned public source revisions, not signature verification results.

Two old presets exercise legacy top-level Bonsai draft parameters and Flash
local model options with different device budgets, a draft directory, and a
synthetic Boost key. Only temporary paths and the computed weight key are
replaced with tokens. The test computes the historical path/size/mtime digest
independently of the current implementation. No actual model or machine record
is included.

To regenerate deliberately (from the repository root, the historical commit
available locally, POSIX shell):

```sh
old=$(mktemp -d) || exit 1
git archive e30316b0762299e3bb359c07405759fda9355b03 tools | tar -x -C "$old"
PYTHONPATH="$old" python tests/reference/studio_migration/generate.py > "$old/fixture.json"
cmp "$old/fixture.json" tests/reference/studio_migration/first-public-snapshot.json
rm -rf "$old"
```

Normal tests use only the checked-in fixture, with no historical code execution,
downloads, engine binary, GPU or user data. Run `python -m unittest discover -s tests -p test_studio_migration.py`.
Tests cover actual persistence APIs, including the current inventory rejecting a
legacy saved grant that exceeds the detected card capacity. The legacy format
has PCI/name only: a same-slot, same-name replacement is not independently
attested, and these tests do not verify physical hardware or inference.
