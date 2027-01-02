"""Make synthetic Malayalam fixtures from the paired labels and local English test voice."""

import sys
from pathlib import Path

import modal
import modal_call
import voice_codec
from desktop_worker import budget


def prepare():
    if "--zero-spend-verified" not in sys.argv:
        raise SystemExit("Check spend limit before generating test audio")
    w = modal.Workspace.from_context()
    w.hydrate()
    cache = modal_call.host.CACHE
    if (
        w.name
        != (cache / "swara-workspace.txt").read_text(encoding="utf-8-sig").strip()
    ):
        raise RuntimeError("Unexpected workspace")
    print("Estimated credits", budget(w.billing.summary()))
    modal_call.verify_pack()
    app = modal.App("swara-interpret-test")
    Worker = modal_call.make_worker(modal, app)
    labels = (
        Path(__file__)
        .with_name("interpret_samples.tsv")
        .read_text(encoding="utf-8-sig")
    )
    with app.run():
        worker = Worker()
        for i, line in enumerate(labels.splitlines()):
            dest = cache / f"interpret/ml-{i}.wav"
            if dest.exists():
                continue
            en, ml = line.split("\t")
            data = voice_codec.compress(
                modal_call.sample(f"interpret/en-{i}.wav"), 16000
            )
            out = worker.say.remote(
                data, {"text": en, "target": "ml", "translation": ml}
            )
            dest.write_bytes(voice_codec.decode_voice(out))
            print(i, dest.stat().st_size)


if __name__ == "__main__":
    prepare()
