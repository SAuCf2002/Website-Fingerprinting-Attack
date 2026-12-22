# Remote Server Access

## Target Host (Dynamic)

- Remote servers change frequently, so no single SSH host alias is pinned to this project.
- The local machine may have multiple SSH hosts configured; treat only an explicitly specified alias as this project's target.
- When a task requires remote access and the current conversation does not name a host alias, ask the user to specify it before connecting—never guess or try other configured hosts.

## Role Boundary & Working Directory

- **Local Windows**: source-of-truth repository for all code, scripts, and documentation; perform all code edits locally.
- **Remote host**: compute-only environment for GPU/CPU testing, training, and experiments; do not edit code directly on the remote host.
- **Default remote working directory**: `~/autodl-tmp/Website-Fingerprinting-Attack` (`~/autodl-tmp/<repo-name>`).

## Connection & Privileges

- Connect with Windows built-in OpenSSH (`ssh`) using the preconfigured local host aliases and SSH public-key authentication. Proceed directly without asking the user to generate keys, configure SSH login, or provide passwords.
- Within the scope of an authorized task, connect and execute necessary commands directly without re-confirming each individual SSH connection.
- The remote login user is `root`; remote commands run with administrator privileges by default.

## Verification & Sync Notes

- **Local Windows**: source editing and Git only (local Miniconda does not have `torch`/`pytest` installed). Prefer `git fetch origin` + `git merge --ff-only origin/main` over `git pull` on Windows to avoid credential-helper hangs.
- **Remote CPU verification command** (static checks + tests; does not disturb active GPU workloads):
  ```powershell
  ssh <host> 'cd ~/autodl-tmp/Website-Fingerprinting-Attack && /root/autodl-tmp/package/mymamba/bin/python -m ruff check . && /root/autodl-tmp/package/mymamba/bin/python -m mypy && env CUDA_VISIBLE_DEVICES= /root/autodl-tmp/package/mymamba/bin/python -m pytest -q'
  ```
- **Windows PowerShell 5.1 → SSH idioms**:
  - Use `env CUDA_VISIBLE_DEVICES=` instead of `CUDA_VISIBLE_DEVICES=""` (PowerShell strips inner empty quotes).
  - For multi-file sync, archive to a local scratch tarball (`tar -czf <scratch>/sync.tar.gz ...`), transfer via `scp`, and extract + remove remotely (`tar -xzf /tmp/wfa_sync.tar.gz && rm -f /tmp/wfa_sync.tar.gz`). PowerShell 5.1 corrupts binary `tar -cf - | ssh` pipes.
  - For multi-line remote Python scripts, pipe via stdin: `@' ... '@ | ssh <host> /root/autodl-tmp/package/mymamba/bin/python -`.
  - Avoid bash heredocs (`<<'EOF'`) and nested double quotes inside `ssh <host> '...'` calls.
- **Stale file cleanup**: When renaming or deleting local directories/files before syncing via `scp`, remove the corresponding obsolete paths on the remote directory first so old modules cannot shadow refactored ones.
