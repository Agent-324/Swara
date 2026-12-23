# Swara project workflow

After each completed Swara update, run the relevant tests, inspect the diff and commit only the intended project files. Push the commit to the current branch's configured upstream and verify the remote commit before reporting success. Respect explicit requests to keep a change local.

Keep credentials, recordings, model weights, private transcripts, speaker metadata and unrelated documents out of Git. Preserve unrelated work. Never force-push. If the remote has diverged, inspect the differences and resolve them safely or report the conflict.
