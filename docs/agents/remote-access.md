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
