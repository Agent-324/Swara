"""Local worktree coordination. No cloud credentials or other checkout files needed."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRANCHES = ("codex/work", "antigravity/work")
TESTS = [
    "demo.test_interpret",
    "demo.test_mobile",
    "demo.test_turns",
    "demo.test_launcher",
    "demo.test_modal_call",
    "demo.test_foreground",
    "demo.test_bridge",
    "demo.test_classroom",
    "test_gate",
    "test_live_translation",
    "test_translation",
    "tts.test_performance",
    "tts.test_timing",
    "tts.test_blind_voice",
    "demo.test_spoken_ml",
]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf8").strip()


def paths(names):
    result = set()
    for name in names:
        path = (ROOT / name).resolve()
        if path == ROOT or not path.is_relative_to(ROOT):
            raise SystemExit(
                "Reserve specific files or directories inside this checkout."
            )
        rel = path.relative_to(ROOT)
        if rel.parts[0].casefold() in {".git", ".asr-panel", ".venv", ".gama-env"}:
            raise SystemExit("Keep local state out of the task list.")
        result.add(rel.as_posix().casefold())
    return sorted(result)


def covers(parent, name):
    return name == parent or name.startswith(parent + "/")


def configure(branch, common):
    private = Path(git("rev-parse", "--absolute-git-dir"))
    if private.parent != common / "worktrees":
        raise SystemExit("Setup requires a linked Git worktree.")
    hooks = private / "swara-hooks"
    original = Path(git("rev-parse", "--path-format=absolute", "--git-path", "hooks"))
    if original != hooks and (
        any(p.suffix != ".sample" for p in original.glob("*"))
        or "core.hookspath" in git("config", "--name-only", "--list").splitlines()
    ):
        raise SystemExit(
            "Existing hooks detected. Review them before enabling Swara hooks."
        )
    if (
        git("config", "--get", "core.bare") != "false"
        or "core.worktree"
        in git("config", "--local", "--name-only", "--list").splitlines()
    ):
        raise SystemExit("Review this repository's worktree settings manually.")
    if (
        original == hooks
        and git("config", "--worktree", "--get", "swara.branch") != branch
    ):
        raise SystemExit("Switch back to the assigned branch.")
    hooks.mkdir(exist_ok=True)
    hook = """#!/bin/sh
set -eu
ref=refs/heads/BRANCH
deny() { echo "Swara allows only $ref in this worktree." >&2; exit 1; }
[ "$(git symbolic-ref -q HEAD)" = "$ref" ] || deny
"""
    push = (
        hook
        + """[ "$1" = origin ] || deny
while read -r localref new remoteref old; do
    [ "$remoteref" = "$ref" ] && [ "$localref" != "(delete)" ] || deny
    [ "$new" = "$(git rev-parse HEAD)" ] || deny
    case "$old" in
        *[!0]*) git merge-base --is-ancestor "$old" "$new" || deny ;;
    esac
done
"""
    )
    commit = hook + "exec .venv/Scripts/python.exe -X utf8 tools/team.py guard\n"
    for name, body in [("pre-commit", commit), ("pre-push", push)]:
        path = hooks / name
        path.write_text(body.replace("BRANCH", branch), encoding="utf8", newline="\n")
        path.chmod(0o755)
    git("config", "--local", "extensions.worktreeConfig", "true")
    git("config", "--worktree", "core.hooksPath", hooks.as_posix())
    git("config", "--worktree", "swara.branch", branch)
    (ROOT / ".swara-agent").write_text(branch + "\n", encoding="utf8")
    print("Enabled local commit and push checks for", branch)


def tests():
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join(
            str(ROOT / p) for p in ("demo", ".asr-panel/demo-deps", ".asr-panel/deps")
        ),
        PYTHONNOUSERSITE="1",
        CUDA_VISIBLE_DEVICES="-1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    commands = [
        [sys.executable, "-X", "utf8", "-m", "unittest", *TESTS],
        ["node", "demo/test_pauses.cjs"],
        ["node", "demo/test_replies.cjs"],
    ]
    for cmd in commands:
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    print("Offline CPU and browser checks passed in", ROOT.name)


def coordinate(db, branch, args):
    db.execute("BEGIN IMMEDIATE")
    db.execute("""CREATE TABLE IF NOT EXISTS tasks
        (owner TEXT PRIMARY KEY, state TEXT, note TEXT, files TEXT, revision TEXT)""")
    board = {
        r[0]: (r[1], r[2], json.loads(r[3]), r[4])
        for r in db.execute("SELECT * FROM tasks")
    }
    if args.action == "status":
        print(f"{ROOT}  [{branch}]  {git('rev-parse', '--short', 'HEAD')}")
        for owner in BRANCHES:
            state, note, files, revision = board.get(owner, ("idle", "", [], ""))
            print(f"{owner}  {state} {revision}  {note}")
            if files:
                print("  " + ", ".join(files))
        return
    state, note, mine, _ = board.get(branch, ("idle", "", [], ""))
    if args.action == "claim":
        if state == "active" and note != args.note:
            raise SystemExit(
                "Already active. Finish the existing task or extend its original claim."
            )
        files = paths(args.files + (mine if state == "active" else []))
        for owner, (other, _, reserved, _) in board.items():
            if owner == branch or other != "active":
                continue
            for path in files:
                if any(covers(p, path) or covers(path, p) for p in reserved):
                    raise SystemExit(f"{path} overlaps an active claim by {owner}.")
        db.execute(
            "INSERT OR REPLACE INTO tasks VALUES (?, 'active', ?, ?, '')",
            (branch, args.note, json.dumps(files)),
        )
        print("Reserved", ", ".join(files), "for", branch)
        return
    if state != "active":
        raise SystemExit('Start with .\\team.cmd claim "task" path [path ...]')
    if args.action == "guard":
        staged = git("diff", "--cached", "--no-renames", "--name-only", "-z").strip(
            "\0"
        )
        for path in staged.split("\0") if staged else []:
            if not any(covers(p, path.casefold()) for p in mine):
                raise SystemExit(
                    f"{path} is outside this task. Extend your claim before committing."
                )
        return
    if git("status", "--porcelain"):
        raise SystemExit("Leave a clean checkout before releasing your paths.")
    if git("rev-parse", "--abbrev-ref", "@{u}") != "origin/" + branch or git(
        "rev-parse", "HEAD"
    ) != git("rev-parse", "@{u}"):
        raise SystemExit("Finish publishing to your own upstream before handing off.")
    revision = git("rev-parse", "--short", "HEAD")
    db.execute(
        "UPDATE tasks SET state='ready', note=?, revision=? WHERE owner=?",
        (args.note, revision, branch),
    )
    print("Released paths. Review", branch, revision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ["setup", "test", "status", "guard"]:
        commands.add_parser(name)
    commands.add_parser("done").add_argument("note")
    claim = commands.add_parser("claim")
    claim.add_argument("note")
    claim.add_argument("files", nargs="+")
    args = parser.parse_args()
    branch = git("branch", "--show-current")
    if args.action == "test":
        return tests()
    common = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir"))
    if args.action != "status":
        if branch not in BRANCHES:
            raise SystemExit("Use the assigned agent checkout.")
        if args.action == "setup":
            return configure(branch, common)
        if git("config", "--worktree", "--get", "swara.branch") != branch:
            raise SystemExit("Wrong worktree for this branch.")
    with sqlite3.connect(common / "swara-tasks.sqlite", timeout=10) as db:
        coordinate(db, branch, args)


if __name__ == "__main__":
    main()
