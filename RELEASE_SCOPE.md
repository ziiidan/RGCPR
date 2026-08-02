# Anonymous Release Scope

## Included

The release contains the minimum complete runtime needed to inspect and execute
RGCPR:

1. Deep visual prompt model and learner.
2. Task stream and deterministic partition construction.
3. Prompt packet, descriptor, cache, relay, and provenance logic.
4. Receiver-guided proposal, utility gate, Guard repair, and persistent writeback.
5. Configuration validation and reproducibility setup.
6. Final-method, mechanism-ablation, and same-state causal launchers.
7. Small public tests that do not depend on stored experiment results.

`baseline_adapters.py` remains in the runtime because configuration validation
and the shared simulator import its compatibility types. The public launcher
does not select those compatibility modes; the released default is RGCPR.

## Excluded

- CIFAR-10, CIFAR-100, and any other raw or processed datasets.
- ImageNet pretrained checkpoints or trained prompt tensors.
- All `outputs*`, `analysis*`, logs, summaries, CSV result ledgers, and archives.
- Plotting, statistical aggregation, paper-table, and figure-generation code.
- Manuscript source, reviewer reports, planning notes, and local documentation.
- Historical BRIDGE-PFL, mobile-cache, synthetic exploration, and retired launchers.
- Git history and local environment metadata.

## Before Publishing

Run:

```bash
python3 scripts/verify_release.py
python3 -m unittest discover -s tests -p 'test_*.py'
```

Then create the anonymous repository from the contents of this directory, not
from its parent directory and not by preserving the original Git history.
