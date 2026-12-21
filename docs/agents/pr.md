# Pull Request Conventions

## Structure & Language

- Use the `pr` skill to draft the PR body, keeping its three-section structure with Chinese headings and prose:
  - **变更摘要** (Summary)
  - **验证证据** (Evidence, including before/after verification)
  - **合并风险** (Merge Danger, including rollback difficulty and blast radius)
- Write PR titles in Chinese so the main change is clear; no fixed prefix or format is required.
- Write PR bodies in Chinese; keep code identifiers, commands, file paths, actual command outputs, and necessary technical terms in their original form.

## Issue Linking

- Use closing keywords (e.g., `Closes #<n>`) only when the PR completely resolves the target issue.
- Reference partially completed tasks or parent specs with non-closing links (e.g., `Part of #<n>` or `Refs #<n>`) so they are not closed prematurely.

## Push, Creation & Review

- Pushing branches and creating or updating PRs on GitHub require explicit user authorization. Invoking the `pr` skill to draft a PR body does not authorize publishing the PR.
- Without authorization, provide the drafted PR title, body, and manual commands for the user.
- Final review and merging are performed by the user; AI never merges PRs or bypasses branch protection.
- After receiving review feedback, fix the issues, re-verify, and update the same PR once authorized.
