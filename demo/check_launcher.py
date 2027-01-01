"""Integration check of the real launcher. Uses Modal credits and synthetic speech."""

import asyncio
import os
import sys
import threading
import time
import tkinter as tk

import launcher


def check():
    os.environ["SWARA_TEST_TIMING"] = "1"
    root = tk.Tk()
    root.withdraw()
    app = launcher.Window(root)
    errors = []
    started = time.monotonic()
    done = threading.Event()

    def exercise():
        try:
            from check_modal import check as call

            asyncio.run(call(turns="--turns" in sys.argv))
        except Exception as exc:  # noqa: BLE001 - redact private WebSocket URLs
            errors.append(type(exc).__name__)
        finally:
            done.set()

    def monitor():
        if time.monotonic() - started > 270 and not app.controller.cancel.is_set():
            errors.append("timeout")
            app.close()
        if not app.controller.running:
            if app.problem:
                errors.append(app.problem)
            root.destroy()
            return
        if app.controller.app_id and "--cancel" in sys.argv and not app.closing:
            print("Closing during startup", flush=True)
            app.close()
        if len(app.images) == 2 and not getattr(app, "testing", False):
            print("Both private invites rendered", flush=True)
            app.testing = True
            threading.Thread(target=exercise, daemon=True).start()
        if done.is_set() and not app.controller.cancel.is_set():
            print("Testing Stop button", flush=True)
            app.power.invoke()
        root.after(200, monitor)

    def report():
        old = app.handle

        def wrapped(event):
            print(event["stage"], flush=True)
            old(event)

        app.handle = wrapped

    report()
    root.after(250, monitor)
    root.mainloop()
    if errors or app.problem or not app.controller.app_id:
        raise RuntimeError(errors or app.problem or "No Modal session")
    if not app.controller.cancel.is_set() or (
        "--cancel" not in sys.argv and not done.is_set()
    ):
        raise RuntimeError("Session ended before the switch test completed")
    assert launcher.confirm_stopped(app.controller.app_id)
    print("Confirmed shutdown", flush=True)


if __name__ == "__main__":
    check()
