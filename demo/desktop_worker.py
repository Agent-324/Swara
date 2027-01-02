"""Desktop session owner. Status goes only to the launcher's private pipe."""

import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "SWARA_UI "
RESERVE = Decimal("2.00")


def emit(stage, **fields):
    print(PREFIX + json.dumps({"stage": stage, **fields}), flush=True)


def budget(summary):
    # Starter's allowance is a guardrail, not a substitute for Modal's
    # workspace spend limit. Leave room for billing lag and startup.
    remaining = Decimal(30) - summary.metered_cost
    if summary.billed_cost > 0 or remaining < RESERVE:
        raise ValueError(
            "Check the workspace balance. Swara needs $2 of free headroom."
        )
    return float(remaining)


def sign_in():
    env = dict(os.environ, BROWSER="unused-browser %s", COLUMNS="180")
    with subprocess.Popen(
        [sys.executable, "-u", "-m", "modal", "token", "new", "--expires-in", "12h"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf8",
        errors="replace",
    ) as proc:
        url = None
        for line in proc.stdout:
            match = re.search(r"https://modal\.com/token-flow/[\w-]+", line)
            if match:
                url = match.group()
                emit("login", url=url)
            code = re.search(r"Enter this code:\s*([A-Z0-9-]+)", line)
            if url and code:
                emit("login", url=url, code=code[1])
        if proc.wait():
            raise RuntimeError("Modal login was not completed.")


class Session:
    def __init__(self):
        self.stop = threading.Event()
        self.app = None
        self.serving = False
        self.last = None

    def watch(self):
        # EOF includes the launcher exiting unexpectedly.
        os.read(sys.stdin.fileno(), 1)
        self.stop.set()
        if self.app and self.app.app_id and not self.serving:
            try:
                self.app.stop()
            except Exception:  # noqa: BLE001 - launcher also verifies shutdown
                emit("stopping")

    def starting(self, app):
        self.app = app
        emit("preparing")

        def identify():
            # A stop request can arrive while Modal is still allocating an ID.
            # Report the ID even then, so the parent can verify cleanup.
            while not app.app_id:
                time.sleep(0.1)
            emit("instance", app_id=app.app_id)

        threading.Thread(target=identify, daemon=True).start()

    def warming(self):
        emit("warming", app_id=self.app.app_id)

    def connecting(self):
        self.serving = True
        emit("connecting")

    def update(self, room, deadline):
        state = room.phone_state, len(room.people), room.url
        if state == self.last:
            return
        self.last = state
        emit(
            "room",
            network=room.phone_state,
            callers=len(room.people),
            links=[room.url + "/#" + token for token in room.tokens],
            remaining=max(0, int(deadline - time.monotonic())),
        )


def run():
    import modal
    import modal_call

    session = Session()
    threading.Thread(target=session.watch, daemon=True).start()
    emit("account")
    try:
        workspace = modal.Workspace.from_context()
        workspace.hydrate()
        summary = workspace.billing.summary()
    except modal.exception.AuthError:
        emit("expired")
        return
    expected = (
        (ROOT / ".asr-panel/swara-workspace.txt")
        .read_text(encoding="utf-8-sig")
        .strip()
    )
    if not expected or workspace.name != expected:
        emit(
            "error",
            detail="Modal workspace changed. Check the account before starting.",
        )
        return
    try:
        credits = budget(summary)
    except ValueError as exc:
        emit("error", detail=str(exc))
        return
    if not session.stop.is_set():
        emit("verified", credits=credits)
        modal_call.main(desktop=session)
    emit("closed")


if __name__ == "__main__":
    if (ROOT / ".swara-agent").exists():
        raise SystemExit("Use the main Swara checkout for live calls.")
    try:
        if "--login" in sys.argv:
            sign_in()
            emit("signed_in")
        else:
            # A second shortcut click cannot start a second GPU during warm-up.
            with socket.socket() as guard:
                guard.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                guard.bind(("127.0.0.1", 8780))
                run()
    except Exception as exc:
        if isinstance(exc, OSError) and getattr(exc, "winerror", None) in (
            10048,
            10013,
        ):
            emit(
                "error",
                detail="Another call is open. Stop the old session before starting.",
            )
        else:
            emit(
                "error",
                detail=f"Startup failed ({type(exc).__name__}). Check Modal, the network and model files.",
            )
        raise
