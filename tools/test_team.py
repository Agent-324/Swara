"""Exercise real hooks and simultaneous reservations using a disposable local remote."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def run(folder, *cmd, ok=True):
    result = subprocess.run(
        cmd, cwd=folder, check=False, capture_output=True, text=True, encoding="utf8"
    )
    if (result.returncode == 0) != ok:
        raise AssertionError(f"{cmd}: {result.stdout} {result.stderr}")
    return result.stdout + result.stderr


def team(folder, *cmd, ok=True):
    return run(folder, sys.executable, "tools/team.py", *cmd, ok=ok)


@unittest.skipUnless(
    os.name == "nt", "Swara's hooks use the Windows Python environment"
)
class Team(unittest.TestCase):
    def test_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            main = base / "main"
            run(base, "git", "init", "--bare", "origin")
            run(base, "git", "init", "-b", "main", "main")
            run(main, "git", "config", "user.name", "Swara Test")
            run(main, "git", "config", "user.email", "local@example.invalid")
            run(main, "git", "remote", "add", "origin", str(base / "origin"))
            (main / "tools").mkdir()
            shutil.copyfile(Path(__file__).with_name("team.py"), main / "tools/team.py")
            (main / ".gitignore").write_text(".venv/\n.swara-agent\n")
            run(main, "git", "add", ".")
            run(main, "git", "commit", "-m", "base")
            run(main, "git", "push", "-u", "origin", "main")
            folders = [base / "codex", base / "antigravity"]
            for folder in folders:
                branch = folder.name + "/work"
                run(main, "git", "worktree", "add", "-b", branch, str(folder))
                venv.EnvBuilder(with_pip=False).create(folder / ".venv")
                team(folder, "setup")
                team(folder, "setup")
                run(folder, "git", "push", "-u", "origin", branch)
            a, b = folders
            with ThreadPoolExecutor(max_workers=2) as pool:
                tasks = [
                    pool.submit(team, f, "claim", f.name, f.name + ".txt")
                    for f in folders
                ]
                for future in tasks:
                    future.result()
            self.assertIn("overlaps", team(b, "claim", b.name, "CODEX.txt", ok=False))
            team(a, "claim", a.name, "tts")
            self.assertIn(
                "overlaps", team(b, "claim", b.name, "tts/module.py", ok=False)
            )
            self.assertIn("inside", team(a, "claim", a.name, "../foo", ok=False))
            (a / "codex.txt").write_text("change")
            (a / "other.txt").write_text("extra")
            run(a, "git", "add", "codex.txt", "other.txt")
            self.assertIn("outside", run(a, "git", "commit", "-m", "blocked", ok=False))
            run(a, "git", "restore", "--staged", "other.txt")
            (a / "other.txt").unlink()
            run(a, "git", "commit", "-m", "valid")
            self.assertIn("publishing", team(a, "done", "too early", ok=False))
            for branch in ["main", "antigravity/work"]:
                self.assertIn(
                    "Swara allows only",
                    run(a, "git", "push", "origin", "HEAD:" + branch, ok=False),
                )
            run(a, "git", "push")
            team(a, "done", "ready")
            self.assertIn("ready", team(b, "status"))
            self.assertFalse((b / "codex.txt").exists())
            self.assertEqual(run(main, "git", "status", "--porcelain"), "")
            self.assertEqual(run(b, "git", "status", "--porcelain"), "")
            self.assertEqual(
                run(main, "git", "rev-parse", "HEAD"),
                run(main, "git", "rev-parse", "origin/main"),
            )
