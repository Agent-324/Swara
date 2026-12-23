# Swara project workflow

After each completed Swara update, run the relevant tests, stage only the intended project files and inspect the staged diff. Run `pwsh -File ./publish-update.ps1 -Message "Describe the change"` to commit, push to the branch's configured upstream and verify the remote commit. This is the default for Codex updates. Respect explicit requests to keep a change local.

Keep credentials, recordings, model weights, private transcripts, speaker metadata and unrelated documents out of Git. Preserve unrelated work. Never force-push. If the remote has diverged, inspect the differences and resolve them safely or report the conflict.
