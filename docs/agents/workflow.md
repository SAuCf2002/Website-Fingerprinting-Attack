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
