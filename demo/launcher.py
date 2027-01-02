"""One Windows shortcut controls an isolated Swara room and its Modal app."""

import base64
import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
import webbrowser
from pathlib import Path

from desktop_worker import PREFIX

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".asr-panel"
PYTHON = ROOT / ".venv/Scripts/python.exe"
WORKER = ROOT / "demo/desktop_worker.py"
ENV = dict(
    os.environ,
    PYTHONPATH=os.pathsep.join(str(CACHE / p) for p in ("modal-client", "demo-deps")),
    CUDA_VISIBLE_DEVICES="-1",
    PYTHONUTF8="1",
)
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
sys.path.insert(0, str(CACHE / "demo-deps"))

STAGES = {
    "account": (
        "Checking your workspace",
        "Checking Modal access and this month’s compute usage.",
    ),
    "verified": (
        "Checking model files",
        "Verifying the voice pack and the local speech detector.",
    ),
    "preparing": (
        "Starting Modal",
        "Preparing your private GPU worker. First-time setup can take several minutes.",
    ),
    "warming": (
        "Testing speech and translation",
        "Waiting for the GPU and checking the generated Malayalam audio.",
    ),
    "connecting": (
        "Connecting phones",
        "Starting the secure phone link and local call dashboard.",
    ),
    "stopping": (
        "Stopping Swara",
        "Closing both seats and releasing the Modal worker.",
    ),
}


def modal_cli(*args):
    return subprocess.run(
        [str(PYTHON), "-X", "utf8", "-m", "modal", *args],
        cwd=ROOT,
        env=ENV,
        text=True,
        capture_output=True,
        check=False,
        timeout=18,
        creationflags=FLAGS,
    )


def confirm_stopped(app_id):
    """Only this launch's ephemeral app can be stopped here."""
    if not re.fullmatch(r"ap-[A-Za-z0-9]+", app_id):
        return False
    for attempt in range(4):
        result = modal_cli("app", "list", "--json")
        if result.returncode:
            return False
        apps = json.loads(result.stdout)
        app = next((a for a in apps if a["app_id"] == app_id), None)
        if app is None:
            return False
        if app["state"] == "stopped" and int(app["tasks"]) == 0:
            return True
        if (
            not attempt
            and app["description"] == "swara-call"
            and app["state"] == "ephemeral"
        ):
            modal_cli("app", "stop", "-y", app_id)
        time.sleep(1)
    return False


class Controller:
    """No Tk access from background threads. Don't write private links to disk."""

    def __init__(self):
        self.events = queue.Queue()
        self.running = False
        self.process = None
        self.cancel = threading.Event()
        self.app_id = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.app_id = None
        self.cancel.clear()
        threading.Thread(target=self.manage, daemon=True).start()

    def stop(self):
        if self.cancel.is_set() or not self.running:
            return
        self.cancel.set()
        self.events.put({"stage": "stopping"})
        threading.Thread(target=self.interrupt, daemon=True).start()

    def interrupt(self):
        proc = self.process
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.stdin.close()
            proc.wait(timeout=15 if "--login" not in proc.args else 0.1)
        except subprocess.TimeoutExpired:
            # Kill this worker tree only, including cloudflared or an unfinished login.
            if proc.poll() is None:
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    capture_output=True,
                    check=False,
                    creationflags=FLAGS,
                    timeout=8,
                )
        except OSError:
            pass

    def launch(self, login):
        args = [str(PYTHON), "-X", "utf8", "-u", str(WORKER)]
        if login:
            args.append("--login")
        stage = ""
        with subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf8",
            errors="replace",
            cwd=ROOT,
            env=ENV,
            creationflags=FLAGS,
        ) as proc:
            self.process = proc
            if self.cancel.is_set():
                self.interrupt()
            for line in proc.stdout:
                if os.environ.get("SWARA_TEST_TIMING") == "1" and re.fullmatch(
                    r"(Voice|Caption) [0-9.]+s", line.strip()
                ):
                    print("Host", line.strip(), flush=True)
                if not line.startswith(PREFIX):
                    continue
                event = json.loads(line[len(PREFIX) :])
                stage = event["stage"]
                if stage in ("instance", "warming"):
                    self.app_id = event["app_id"]
                if not self.cancel.is_set() and stage not in (
                    "expired",
                    "closed",
                    "signed_in",
                ):
                    self.events.put(event)
        self.process = None
        return stage

    def manage(self):
        ok = True
        try:
            stage = self.launch(False)
            if stage == "expired" and not self.cancel.is_set():
                stage = self.launch(True)
                if stage == "signed_in" and not self.cancel.is_set():
                    stage = self.launch(False)
            if stage not in ("closed", "error") and not self.cancel.is_set():
                self.events.put(
                    {
                        "stage": "error",
                        "detail": "Swara could not start. Check your login and internet connection.",
                    }
                )
        except (OSError, ValueError, subprocess.SubprocessError):
            self.events.put(
                {
                    "stage": "error",
                    "detail": "Could not run Swara. Check the local installation.",
                }
            )
        finally:
            if self.app_id:
                self.events.put({"stage": "stopping"})
                try:
                    ok = confirm_stopped(self.app_id)
                except (OSError, ValueError, subprocess.SubprocessError):
                    ok = False
            self.events.put({"stage": "finished", "confirmed": ok})


def qr(link):
    import segno

    image = segno.make(link, micro=False)
    out = io.BytesIO()
    image.save(
        out,
        kind="png",
        scale=max(2, 220 // image.symbol_size()[0]),
        dark="#123830",
        light="white",
    )
    return tk.PhotoImage(data=base64.b64encode(out.getvalue()).decode(), format="png")


class Window:
    def __init__(self, root):
        self.root = root
        self.controller = Controller()
        self.closing = False
        self.deadline = None
        self.problem = None
        self.links = []
        self.images = []
        root.title("Swara  ·  Live translator")
        root.configure(bg="#eff6f2")
        root.resizable(False, False)
        icon = CACHE / "swara.ico"
        if icon.exists():
            root.iconbitmap(str(icon))
        root.protocol("WM_DELETE_WINDOW", self.close)
        top = tk.Frame(root, bg="#103c35", padx=24, pady=14)
        top.pack(fill="x")
        tk.Label(
            top, text="Swara", font=("Segoe UI", 20, "bold"), fg="white", bg="#103c35"
        ).pack(side="left")
        self.clock = tk.Label(
            top,
            text="LIVE TRANSLATION",
            font=("Segoe UI", 10, "bold"),
            fg="#a9f3ce",
            bg="#103c35",
        )
        self.clock.pack(side="right")
        self.title = tk.Label(
            root, bg="#eff6f2", fg="#143d39", font=("Segoe UI", 17, "bold")
        )
        self.title.pack(pady=(20, 3))
        self.detail = tk.Label(
            root,
            bg="#eff6f2",
            fg="#335850",
            font=("Segoe UI", 11),
            width=66,
            wraplength=540,
        )
        self.detail.pack(padx=18)
        self.cards = tk.Frame(root, bg="#eff6f2")
        self.cards.pack(pady=10)
        self.cost = tk.Label(
            root,
            text="One shared GPU  ·  30-minute session",
            font=("Segoe UI", 10),
            bg="#eff6f2",
            fg="#475e59",
        )
        self.cost.pack(pady=4)
        self.power = self.button(root, "Stop Swara", self.toggle, "#a33232")
        self.power.pack(pady=(8, 20))
        self.start()
        root.after(100, self.poll)

    def button(self, parent, text, command, bg="#096554"):
        return tk.Button(
            parent,
            text=text,
            command=command,
            font=("Segoe UI", 11, "bold"),
            fg="white",
            bg=bg,
            activebackground="#194a42",
            activeforeground="white",
            bd=0,
            padx=18,
            pady=9,
            cursor="hand2",
        )

    def clear(self):
        for child in self.cards.winfo_children():
            child.destroy()
        self.links = []
        self.images = []

    def message(self, title, detail):
        self.title.config(text=title)
        self.detail.config(text=detail)

    def start(self):
        self.clear()
        self.problem = None
        self.message(*STAGES["account"])
        self.power.config(state="normal", text="Stop Swara", bg="#a33232")
        self.controller.start()

    def toggle(self):
        if self.controller.running:
            self.controller.stop()
        else:
            self.start()

    def close(self):
        if self.controller.running:
            self.closing = True
            self.controller.stop()
        else:
            self.root.destroy()

    def copy(self, text, button):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        button.config(text="Copied")

    def room(self, event):
        self.deadline = time.monotonic() + event["remaining"]
        phone = event["network"] == "ready"
        if phone:
            count = event["callers"]
            self.message(
                [
                    "Ready for two callers",
                    "Waiting for the second caller",
                    "Call connected",
                ][count],
                "Scan a different code on each phone. Choose different languages and wear headphones.",
            )
        elif event["network"] == "local":
            self.message(
                "Laptop only",
                "The phone link is unavailable. Try another network and restart for phones.",
            )
        else:
            self.message(
                "Checking the phone link",
                "Local calls are available while the QR codes connect.",
            )
        links = event["links"]
        if self.links == links and bool(self.images) == phone:
            return
        self.clear()
        self.links = links
        for i, link in enumerate(links):
            card = tk.Frame(self.cards, bg="white", padx=15, pady=12)
            card.pack(side="left", padx=7)
            tk.Label(
                card,
                text=f"Caller {i + 1}",
                bg="white",
                fg="#103c35",
                font=("Segoe UI", 13, "bold"),
            ).pack()
            if phone:
                pic = qr(link)
                self.images.append(pic)
                tk.Label(card, image=pic, bg="white").pack()
                button = self.button(card, "Copy invite", None)
                button.config(command=lambda s=link, b=button: self.copy(s, b))
                button.pack(fill="x", pady=4)
            url = "http://127.0.0.1:8778/#" + link.split("/#")[1]
            self.button(
                card, "Join on laptop", lambda s=url: webbrowser.open(s), "#365954"
            ).pack(fill="x")

    def handle(self, event):
        stage = event["stage"]
        if stage == "error":
            self.problem = event["detail"]
        elif stage == "stopping":
            self.clear()
            self.deadline = None
            self.message(*STAGES[stage])
            self.power.config(state="disabled")
        elif stage == "finished":
            self.controller.running = False
            self.clear()
            self.deadline = None
            if not event["confirmed"]:
                self.closing = False
                self.problem = "Could not verify cloud shutdown. Open Modal Apps and check swara-call."
                self.button(
                    self.cards,
                    "Check Modal",
                    lambda: webbrowser.open("https://modal.com/apps"),
                ).pack()
            if self.closing:
                self.root.destroy()
                return
            self.message(
                "Check Swara" if self.problem else "Swara is off",
                self.problem or "The call has ended and both invitations are closed.",
            )
            self.power.config(state="normal", text="Start Swara", bg="#096554")
        elif self.controller.cancel.is_set():
            return
        elif stage == "room":
            self.room(event)
        elif stage == "login":
            self.clear()
            code = event.get("code", "")
            self.message(
                "Sign in to Modal",
                "Authorize this laptop in your browser. "
                + ("Device code  " + code if code else ""),
            )
            self.button(
                self.cards, "Sign in", lambda: webbrowser.open(event["url"])
            ).pack(side="left", padx=5)
            b = self.button(self.cards, "Copy sign-in link", None)
            b.config(command=lambda: self.copy(event["url"], b))
            b.pack(side="left")
        elif stage in STAGES:
            self.clear()
            self.message(*STAGES[stage])
            if stage == "verified":
                self.cost.config(
                    text=f"Estimated Starter credit left at launch  ·  ${event['credits']:.2f} USD"
                )

    def poll(self):
        while not self.controller.events.empty():
            self.handle(self.controller.events.get_nowait())
            if self.closing and not self.controller.running:
                return
        if self.deadline:
            left = max(0, int(self.deadline - time.monotonic()))
            self.clock.config(text=f"{left // 60:02d}:{left % 60:02d}   REMAINING")
        else:
            self.clock.config(text="LIVE TRANSLATION")
        self.root.after(120, self.poll)


if __name__ == "__main__":
    if (ROOT / ".swara-agent").exists():
        raise SystemExit("Use the main Swara checkout for live calls.")
    root = tk.Tk()
    window = Window(root)
    root.mainloop()
