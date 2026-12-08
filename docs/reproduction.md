# Research reproducibility

| Operation | Command | What it checks |
|---|---|---|
| Smoke | `WIWO_GPU=0 scripts/setup/wiwo smoke --steps 100 --out .state/migration-smoke` | Original weights load, real Full64 mechanics and CSI, V3 branch isolation |
| Archived results | `scripts/setup/wiwo assets verify /path/to/private --profile full --volumes` | Raw, certified, unresolved, model and result bytes |
| V3 deterministic regression | `scripts/setup/wiwo reproduce ssnaes-v3 verify` | Baseline integrity receipt and focused regression |
| Full study entry | `scripts/setup/wiwo reproduce ssnaes-v3 all` | Original staged workflow. Completed stages reuse validated assets. |
| Earlier versions | `scripts/setup/wiwo reproduce ssnaes-v1`, `ssnaes-v2`, or `dcn-v4` | See per-version stages and documented prerequisites |

For fresh reproduction preserve original references and weights. Select a new allowed output directory where the historical CLI supports it, or use a separate checkout. Review the study report and native resource caps before initiating new RT. Keep sealed routes out of model selection. The migration validation uses restored artifacts, a limited Full64 RT job and ordinary mechanics. Scientific experiments do not rerun during installation. [Operator entry points](neural-operators.md) · [Server migration](server-migration.md)
