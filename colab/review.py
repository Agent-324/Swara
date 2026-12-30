"""One explicit notebook action per live turn. No inbound connection or background loop."""

import base64
import re
from getpass import getpass

import numpy as np
import requests


def connect():
    code = getpass("Paste the private code from the Swara dashboard: ").strip()
    if not re.fullmatch(
        r"https://[a-z0-9-]+\.(?:trycloudflare\.com|(?:app\.)?lhr\.life)#[\w-]{43}",
        code,
        re.ASCII,
    ):
        raise ValueError(
            "Copy the host code again. Phone invitations cannot review turns."
        )
    print("Code stored in memory. Run cell 3 after a caption appears.")
    return code.split("#")


def review_once(model, connection):
    url, key = connection

    def post(body):
        with requests.post(
            url + "/review",
            headers={"Authorization": "Bearer " + key},
            json=body,
            allow_redirects=False,
            timeout=(8, 35),
        ) as response:
            if response.status_code == 409:
                print(
                    "No matching turn. Check both permissions and try after the next caption."
                )
                return None
            if response.status_code != 200:
                print("Check the room and copy its host code again in cell 2.")
                return None
            return response.json()

    item = post({"action": "read"})
    if item is None:
        return
    src, dst = item["source"], item["target"]
    if not {src, dst} <= {"ml", "en", "hi", "ta"} or src == dst:
        raise ValueError("Unsupported language pair.")
    audio = base64.b64decode(item["audio"], validate=True)
    print("Laptop", item["text"], "→", item["translation"])
    if audio:
        if not 6400 <= len(audio) <= 320000:
            raise ValueError("Speak one short sentence and retry.")
        samples = np.frombuffer(audio, dtype="<i2").astype("<f4") / 32768
        turn = model.caption(samples, src, dst)
    else:
        turn = {"text": item["text"], "target": dst}
        status, result = model.mt.translate(turn)
        if status != 200:
            raise RuntimeError("Bodhan could not translate this turn.")
        turn["translation"] = result["translation"]
    print("Notebook", turn["text"], "→", turn["translation"])
    if post({"action": "publish", "id": item["id"], **turn}):
        print("Review sent to both callers.")
