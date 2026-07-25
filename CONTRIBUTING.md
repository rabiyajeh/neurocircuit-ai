# Contributing

## Scientific contract

Contributions must preserve the non-clinical boundary, deterministic seed handling, zero-severity equivalence, Dale sign constraints, and distinction between network seeds and trials as replication units.

New perturbations must document the exact mathematical operation, normalized severity mapping, zero-severity behavior, control condition, expected primary outcome, and biological interpretation limits.

New empirical-data adapters require a separate governance review and may not silently transmit, cache, or accept patient data.

## Development checks

```powershell
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\neurocircuit.exe run --config configs\quickstart.yaml
```

Do not merge a change that breaks artifact checksums, report generation, dashboard loading, or the zero-severity tests.

