"""Shared local SraVaani wrapper for live drafts and paced benchmarks."""

import hashlib
import os
from pathlib import Path
import re
import sys

REVISION = "291201c5d96db78d8dcad2ad1f94d381a9fa10c4"
DRAFT_RIGHT = 1
SNAPSHOT = (Path.home() / ".cache/huggingface/hub/models--ARTPARK-IISc--SraVaani-1.0-live"
            / "snapshots" / REVISION)
HASHES = {
    "configuration_sravaani_streaming.py": "e5aeba9ae22238af760440e6da20bc49b64f4e2c64b4effeb263df0296669fa3",
    "modeling_sravaani_streaming.py": "6d9ed92b1485b91fe1d607986969fa1cbb6493a3006b98a6cd782ffa9f7a759e",
    "config.json": "2dbfb532b5255e228f0e99b2568f8bcb569be65faeb4c5562e29d9e79d04dcb1",
    "model-asr-streaming.fp16.ts": "9a0c1612e8a2d85f9d5d20a84c57a268548e7c2c5a39d9dc3f7d501f8a6a06db",
    "preproc.pt": "41254f9f740a401ba566c1bc6fcbcaef144e05f742a1e8212cd8432cc42e1430",
    "tokenizer.model": "34fe21bac7d189a7d5d8b9148bc00083a3654bd990795949604522b8c95d7563",
}


def verify_snapshot():
    for name, expected in HASHES.items():
        with (SNAPSHOT / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected SraVaani file {name}")


def align_encoder_devices(model, torch, capture=False):
    # SraVaani Live 291201c5 traces mask/index creation on CPU. map_location
    # moves tensors but leaves these literal devices inside the TorchScript.
    device = model.device
    if device.type != "cuda":
        return
    model._ensure_loaded()
    for encoder in (model.encoder_first, model.encoder):
        if encoder is None:
            continue
        for module in encoder.modules():
            if not isinstance(module, torch.jit.ScriptModule):
                continue
            for method in module._c._method_names():
                graph = module._c._get_method(method).graph
                for node in graph.findAllNodes("prim::Constant"):
                    output = node.output()
                    if str(output.type()) == "Device" and output.toIValue() == torch.device("cpu"):
                        node.s_("value", str(device))
                    elif capture and str(output.type()) == "Tensor":
                        # Shape arithmetic must not read GPU scalars back to
                        # Python during capture. Keep scalar literals on CPU.
                        value = output.toIValue()
                        if isinstance(value, torch.Tensor) and value.ndim == 0 and value.is_cuda:
                            node.t_("value", value.cpu())


class LocalSraVaani:
    def __init__(self, directory, right, capture=False):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.model = AutoModel.from_pretrained(str(directory.resolve()), local_files_only=True,
                                               trust_remote_code=True)
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        self.model.set_att_context_size([70, right])
        align_encoder_devices(self.model, torch, capture)


class DraftEngine:
    """Use on the same single inference worker as Gama. No audio is stored."""
    def __init__(self):
        import numpy as np
        import torch
        from sravaani_graph import CapturedEncoder

        verify_snapshot()
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path.append(str(Path(__file__).resolve().parent / ".asr-panel/deps"))
        torch.cuda.empty_cache()
        if torch.cuda.mem_get_info()[0] < 2400 * 1024**2:
            raise RuntimeError("Insufficient free GPU memory for early drafts")
        self.torch = torch
        self.enabled = True
        with torch.jit.optimized_execution(False):
            # One extra 80 ms frame reduces speculative wrong-script openings.
            self.model = LocalSraVaani(SNAPSHOT, DRAFT_RIGHT, capture=True).model
            cfg = self.model.config
            self.model.encoder = CapturedEncoder(self.model.encoder, cfg.pre_encode_cache_size + cfg.chunk_size)
            state = None
            for block in np.random.default_rng(0).normal(0, .01, (12, 1280)).astype("f"):
                state, _ = self.step(state, block)
        torch.cuda.empty_cache()

    def step(self, state, samples):
        with self.torch.jit.optimized_execution(False), self.torch.inference_mode():
            if state is None:
                state = self.model.new_stream()
            return state, self.model.stream_audio(state, samples)


class OpeningDraft:
    """One phrase only. Hand off once to Gama, which always owns the final."""
    def __init__(self, engine, language):
        self.engine = engine
        self.state = None
        self.language = language
        self.last = ""

    def choose(self, gama, samples, frame, final):
        if final or gama or not self.engine or not self.engine.enabled:
            self.state = self.engine = None
            return gama, "gama"
        if frame <= 15:
            try:
                self.state, draft = self.engine.step(self.state, samples)
            except Exception as exc:
                print("Disabling SraVaani drafts:", type(exc).__name__, flush=True)
                self.engine.enabled = False
                self.state = self.engine = None
                return gama, "gama"
            # A selected language pair should never get a third script as a preview.
            allowed = {"ml": "ഀ-ൿ", "ta": "஀-௿", "hi": "ऀ-ॿ", "en": ""}
            if draft and (self.language == "auto" or
                          re.fullmatch(r"[\x00-\x7f" + allowed[self.language] + r"’–—]+", draft)):
                self.last = draft
            if frame == 15:
                self.state = None
        return self.last, "sravaani" if self.last else "gama"
