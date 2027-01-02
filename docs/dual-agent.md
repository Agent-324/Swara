# Swara with two coding agents

Use one project per agent on this laptop. Each folder is already a Git worktree. Select **Local Checkout** when asked. Opening another worktree inside either folder would lose its local setup.

| Open this project | Branch | Suggested work |
|---|---|---|
| Swara-Codex in Codex | `codex/work` | Call timing, interpretation, integration tests |
| Swara-Antigravity in Antigravity | `antigravity/work` | Voice research, TTS evaluation, independent review |
| voice-call-translator in Codex | `main` | Review, integration, launching Swara and separately authorized deployments |

All three folders sit beside each other in `Documents\Stuff`. Keep existing conversations that point at **Stuff** or the release folder out of parallel development. Use one editing conversation per agent folder.

## First pair of prompts

**Codex**

> Follow AGENTS.md. Investigate the Malayalam playback backlog using demo/interpret.py and demo/test_interpret.py. Add an offline regression test and propose a fix that preserves playback speed. Stay on codex/work, test and publish your work, then leave a handoff. No GPU or deployment.

**Antigravity**

> Follow AGENTS.md. Review DhVaani alternatives for Malayalam and English, with evidence for latency, intelligibility and speaker identity. Write your findings only in docs/voice-research.md. Stay on antigravity/work, check and publish your work, then leave a handoff. No downloads of model weights, GPU or deployment.

**When both finish**, open the original project and tell Codex

> Read the Swara task board. Review the ready commits on both branches, check for conflicts and regressions, integrate the accepted changes into main, test together and publish. Preserve my local files. Leave Modal off.

## What happens between prompts

Both tools read [AGENTS.md](../AGENTS.md). The board lives in the local Git administration directory. It stores the latest task, reserved paths and handoff per branch. No chat history is shared. The board is local to this repository on this laptop. Only committed changes move between folders, through Git review and integration.

Run these from PowerShell in the appropriate project. The agents can run them for you.

| Command | Purpose |
|---|---|
| `.\team.cmd status` | Show both agents' current tasks and latest handoffs |
| `.\team.cmd claim "Voice research" docs/voice-research.md` | Reserve one or more files or directories before editing |
| `.\team.cmd test` | Run the CPU regression suite and JavaScript checks without the full models |
| `git add -- docs/voice-research.md`, then `git diff --cached` | Stage and review only the intended paths |
| `pwsh -File ./publish-update.ps1 -Message "Review voice alternatives"` | Commit, push that workspace's branch and verify the remote |
| `.\team.cmd done "Voice comparison ready, CPU tests passed"` | Release the paths after publication and record the handoff |

A second claim with the same task name adds paths. A paused task keeps its reservations. If it was abandoned, first check with the owner, preserve any changes and use **done** in that same clean, published folder to release it. Avoid starting another task on a branch with unreviewed commits. A shared task board reduces overlapping edits, but different files can still make conflicting changes to the same behavior.

## Review and start the next task

1. In the original folder, inspect `git status`, run `git fetch origin` and compare the board's ready commit with the matching remote branch. For example, use `git log --oneline main..origin/antigravity/work` and `git diff main...origin/antigravity/work`. Confirm all commits are intended. Preserve existing edits and untracked files.
2. Integrate one reviewed commit at a time. With a clean index and no overlapping edits, use `git merge --no-ff --no-commit <reviewed-commit>`. Inspect the staged result, run tests, and use the publication command on main. Keep the branch history so the agent can fast-forward afterwards. Resolve conflicts with the authors. Leave deployment separate.
3. In each clean agent folder after its work has landed, run `git fetch origin`, `git merge --ff-only origin/main` and `git push`. If the fast-forward fails, inspect the unmerged work before proceeding. Keep the branch intact.

### Isolation and recovery

The worktrees have separate indexes, source files, virtual environments and generated data. Local hooks enforce the assigned branch and reserved paths on ordinary commits and restrict ordinary pushes to that branch. A local marker blocks the standard Swara call and deployment entry points. The original checkout retains the private models, owner code and call configuration.

Both programs run under your Windows account and share Git objects, machine resources and account access. These checks prevent common mistakes. They do not sandbox an agent or replace GitHub branch protection. Keep API keys out of prompts and the task board. Use the original folder for GPU work and one deployment at a time.

To rebuild an agent environment on Windows, use a linked worktree on its assigned branch, Git, PowerShell 7, Node and uv. Each branch must track its same-named origin branch. Run the following inside that agent worktree only.

```powershell
uv venv --python 3.12 .venv
uv pip install --link-mode copy --python .venv/Scripts/python.exe -r tools/agent-requirements.txt
.\team.cmd setup
.\team.cmd test
.venv/Scripts/python.exe -m unittest tools.test_team
```

Setup enables Git's worktree-specific configuration and installs local pre-commit and pre-push checks in the worktree's own Git directory. It refuses to replace unrelated hooks. Re-run setup after reviewing changes to the hook template in `tools/team.py`.
