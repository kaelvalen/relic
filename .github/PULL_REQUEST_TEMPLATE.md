## Summary

Describe what changed and why.

## Type of Change

- [ ] Library code (`relic/`)
- [ ] Experiment runner (`experiments/`)
- [ ] Pre-registration or recorded results (`docs/`, `paper/findings/`)
- [ ] Documentation or paper (`README.md`, `docs/`, `paper/`)
- [ ] Build, CI, or repository tooling

## Verification

- [ ] `.venv/bin/python -m pytest` passes
- [ ] `ruff check relic experiments tests` passes
- [ ] `black --check relic tests` passes
- [ ] If touching `relic/` (store, router, or serving path): verified routes and outputs against a saved evaluation so existing readings do not drift
- [ ] If adding an experiment or results: pre-registration entry is referenced (pinned entries are untouched) and `results/` files are not committed

## Related Issues / Pre-registration Entries

Link any related issues or `prereg-ss*` entries (for example `Closes #12`, `SS160`).
