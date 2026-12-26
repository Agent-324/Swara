"""Synthesize the same translated phrases with local zero-shot models."""

import argparse
import json
from statistics import median
from time import perf_counter

import soundfile as sf
import torch
from cases import ROOT, panel
from engines import RATE, Cloner, audio


def run(name, steps, device, limit, precision, resume):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    start = perf_counter()
    model = Cloner(name, device)
    rows = list(panel())[:limit]
    refs = {path: audio(path) for _, path, _, _ in rows}

    def generate(row, n, seed=42):
        _, path, prompt, target = row
        ref = refs[path]
        with torch.autocast(
            device_type=device, enabled=precision == "bf16", dtype=torch.bfloat16
        ):
            return model.speak(ref, prompt, target, n, len(ref) / RATE, seed=seed)

    generate(rows[0], steps[0])
    print(name, "load + first", round(perf_counter() - start, 2), flush=True)
    for n in steps:
        out = ROOT / f"{name}-{n}-{device}-{precision}"
        out.mkdir(exist_ok=True)
        timings = []
        log = out / "times.jsonl"
        done = (
            {json.loads(line)["id"] for line in log.read_text().splitlines()}
            if resume and log.exists()
            else set()
        )
        for file in ("acoustic.jsonl", "heard.jsonl"):
            (out / file).unlink(missing_ok=True)
        with log.open("a" if resume else "w", encoding="utf8") as f:
            for row in rows:
                ident = row[0]
                if ident in done:
                    continue
                start = perf_counter()
                retry = False
                try:
                    samples = generate(row, n)
                except ValueError as e:
                    if str(e) != "Invalid audio":
                        raise
                    retry = True
                    print("retry", ident, flush=True)
                    samples = generate(row, n, 43)
                ms = round(1000 * (perf_counter() - start), 1)
                timings.append(ms)
                sf.write(out / (ident + ".wav"), samples, RATE)
                print(
                    json.dumps(
                        {
                            "id": ident,
                            "retry": retry,
                            "ms": ms,
                            "seconds": len(samples) / RATE,
                        }
                    ),
                    file=f,
                    flush=True,
                )
        print(
            out.name,
            len(rows),
            median(timings) if timings else None,
            round(torch.cuda.max_memory_allocated() / 2**20)
            if device == "cuda"
            else "-",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=("dh", "f5", "dhee"))
    p.add_argument("--steps", nargs="+", type=int, default=[8, 16])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--precision", choices=["tf32", "bf16"], default="tf32")
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--resume", action="store_true")
    run(**vars(p.parse_args()))
