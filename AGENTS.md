# Swara project workflow

## Parallel work

First run `git branch --show-current` and `.\team.cmd status` from the project root. Read [the handoff guide](docs/dual-agent.md) and [current Phase 1 measurements](docs/phase1.md). The two worktrees share Git history and a local task board. Conversations, uncommitted changes and Python environments are separate.

- Codex development belongs in Swara-Codex on `codex/work`. Antigravity development belongs in Swara-Antigravity on `antigravity/work`. Use one writer per worktree. Stay in the assigned checkout. If opened in the parent folder, choose your dedicated worktree. Use the original `main` checkout for integration, the original launchers, model benchmarks and deployment.
- Before editing in an agent worktree, run `.\team.cmd claim "short task name" path1 path2` with specific relative files or directories. Repeat with the same task name to add paths. Respect active reservations. Read-only review needs no claim. Keep secrets and personal information off the board.
- Use `.\team.cmd test` and relevant focused tests. Keep generated data inside this worktree. Use free loopback ports for local tests. Do not start a live room, use a GPU, access another checkout's private files, deploy or change other branches from an agent worktree.
- Follow the publication instructions below on your own branch. Then run `.\team.cmd done "summary, tests and limitations"` and report the branch and commit. For a local-only change preserve the claim while changes remain. Never bypass hooks, reset another checkout or force-push.
- When asked to integrate, use the original checkout. Review each ready branch and its scope, test the combined changes and publish the reviewed result to main. Deployment requires a separate user request.

After each completed Swara update, run the relevant tests, stage only the intended project files and inspect the staged diff. Run `pwsh -File ./publish-update.ps1 -Message "Describe the change"` to commit, push to the branch's configured upstream and verify the remote commit. This is the default for Codex updates. Respect explicit requests to keep a change local.

Keep credentials, recordings, model weights, private transcripts, speaker metadata and unrelated documents out of Git. Preserve unrelated work. Never force-push. If the remote has diverged, inspect the differences and resolve them safely or report the conflict.
