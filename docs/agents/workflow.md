# Collaboration Workflow

## Clarification & Task Preparation

- When a new idea is raised, inspect the current repository state first, then clarify goals, scope, interactions, acceptance criteria, and non-goals in rounds.
- AI investigates and recommends; the user confirms key decisions. Use `research` or `prototype` on demand for technical uncertainty.
- For larger work, follow **clarification → spec → tickets → implementation**, recording artifacts in this repo's GitHub Issues per `docs/agents/issue-tracker.md`. Confirm the ticket breakdown with the user before proceeding.
- Simple, well-defined small changes may go directly to implementation without generating a spec or tickets.
- At the end of each stage, summarize the outcome and suggest the next command; wait for explicit user invocation before crossing into any user-triggered stage.

## Branching & Implementation

- Check the current branch and working tree before making edits; preserve existing local changes.
- Work on a non-`main` branch and merge to `main` via PR while respecting branch protection.
- Conventions specific to the shared skills repository (such as creating a date branch after every push) do not apply to this project.
- Once the user triggers `/implement`, follow the skill to run `tdd` and `code-review` (implement, verify, self-review, and fix) without asking the user to invoke each auxiliary step manually.
- **Migration-first cleanup**: When migrating code from the legacy remote repository, treat the remote code strictly as a behavioral reference rather than copying it verbatim. Before writing local code, inspect actual callers/configs (read-only) to identify dead branches, unused wrappers, and shallow `args: Any` interfaces; confirm the simplification and deepening plan with the user first, then implement cleanly locally (while respecting ADR-0003 checkpoint invariants). Record any deferred hooks or follow-up seams as comments on the corresponding GitHub Issues so nothing is forgotten.
- **Chinese docstrings & inline comments**: Every newly authored or refactored module and function must include Chinese docstrings covering when to use it, every input parameter, and its return value/side effects, along with concise Chinese inline comments on key or non-obvious logic.
- Confirm any material change to scope or acceptance criteria with the user before expanding the task.

## Verification & Delivery

- Run the checks that actually exist in this project and relate to the change (tests, typecheck, lint, build). When pages or UI change and runtime conditions allow, inspect the actual rendered page.
- Every delivery report must state:
  1. **What changed**
  2. **Actual checks run and their results**
  3. **What was not verified and why**
- Keep evidence factual: mark unrun checks as not run rather than passing. AI self-verification does not equal user acceptance.

## Release Boundary

- Merging to `main` does not mean deployed or live. Deployment, domain and HTTPS verification, production acceptance, and rollback are a separate phase executed per release conventions and explicit user authorization.
