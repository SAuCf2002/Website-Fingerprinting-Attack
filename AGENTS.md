## Agent skills

### Issue tracker

Issues and specs are tracked in GitHub Issues for `SAuCf2002/Website-Fingerprinting-Attack` via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five default triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

## User-Triggered Stage Gates

The skills below set `disable-model-invocation: true`. At the end of a stage, report results and suggest the next command, then wait for explicit user invocation before advancing:

| Command | When the user triggers it |
| --- | --- |
| `/grill-with-docs` | Full requirement clarification and domain modeling |
| `/to-spec` | Turning agreed requirements into a spec |
| `/to-tickets` | Breaking a larger requirement into actionable tickets |
| `/triage` | Reviewing or categorizing existing issues |
| `/implement` | Default implementation once requirements or tasks are clear |
| `/implement-spec` | Multi-ticket execution across an entire spec (opt-in, not default) |
| `/retro` | Post-stage retrospective on collaboration and project setup |

## Core Conventions & References

- **Workflow & clean-room migration**: Inspect the repo first, clarify scope before coding, and audit legacy remote references for simplification before implementing locally. See `docs/agents/workflow.md`.
- **Coding standards**: Narrow explicit interfaces, single source of truth for defaults (`run.py`), model-agnostic backbone seams (ADR-0004), GPU-first execution, read-only `.h5` datasets, readable naming with key-only remapping (ADR-0003), and Chinese docstrings/inline comments. See `CODING_STANDARDS.md`.
- **Branch & authorization gates**: Develop on a non-`main` branch and merge via PR without bypassing branch protection. Pushing branches, creating/updating PRs, merging, and releasing require explicit user authorization; AI never merges PRs. See `docs/agents/pr.md`.
- **Honest evidence**: Report only checks actually executed and their real results, alongside unverified items and reasons. AI self-checks do not substitute for user acceptance.
- **Remote compute**: Local Windows is source-only; confirm the SSH host alias whenever unspecified before running remote tests or compute. See `docs/agents/remote-access.md`.
