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

- **Clarify before coding**: Inspect the repo first, then clarify goals, scope, interactions, acceptance criteria, and non-goals before implementing; small, clear edits may proceed directly. For clarification, branching, implementation, verification, delivery, and release boundaries, read `docs/agents/workflow.md`.
- **Clean-room migration (optimize before coding)**: Treat legacy remote code as a logic reference only—never copy it verbatim. After confirming scope and before writing code, audit for dead/unused branches and deepening opportunities (prefer narrow explicit interfaces over `args: Any`), align the simplification plan with the user first, and then implement cleanly locally while preserving ADR-0003 checkpoint compatibility invariants.
- **Chinese code annotations**: Write Chinese docstrings for every new or refactored module and function explaining **when to use it**, **every input parameter**, and **its output/side effects**, plus Chinese inline comments at key or non-obvious logic.
- **Branch & authorization gates**: Develop on a non-`main` branch and merge via PR without bypassing branch protection. Pushing branches, creating/updating PRs, merging, and releasing require explicit user authorization; AI never merges PRs. For PR formatting, issue linking, and review loops, read `docs/agents/pr.md`.
- **Honest evidence**: Report only checks actually executed and their real results, alongside unverified items and reasons. AI self-checks do not substitute for user acceptance.
- **Remote compute**: Local Windows is the source repo; remote hosts are compute-only (GPU/CPU) and change frequently, so confirm the SSH host alias whenever unspecified. For Windows OpenSSH usage, working directory, and privilege rules, read `docs/agents/remote-access.md`.
