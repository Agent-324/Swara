"""Local, single-phrase benchmark adapters. No network calls or caller recordings."""

import json
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from safetensors.torch import load_file
from vocos import Vocos

ROOT = Path(__file__).resolve().parents[1] / ".asr-panel" / "tts"
RATE = 24000


def audio(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim != 1:
        raise ValueError("Expected mono")
    value = torch.from_numpy(x)
    if sr != RATE:
        value = torchaudio.functional.resample(value, sr, RATE)
    return value


def load_vocoder():
    v = Vocos.from_hparams(str(ROOT / "vocos/config.yaml"))
    w = torch.load(
        ROOT / "vocos/pytorch_model.bin", map_location="cpu", weights_only=True
    )
    v.load_state_dict(w)
    return v.eval()


class Cloner:
    def __init__(self, name, device):
        self.device = device
        self.name = name
        self.vocoder = load_vocoder()
        if name == "dh":
            folder = ROOT / "dh"
            sys.path.insert(0, str(folder / "_backend"))
            from zipvoice.models.zipvoice import ZipVoice
            from zipvoice.tokenizer.tokenizer import SimpleTokenizer

            self.tok = SimpleTokenizer(str(folder / "tokens.txt"))
            cfg = json.loads((folder / "model.json").read_text(encoding="utf8"))
            net = ZipVoice(
                **cfg["model"], vocab_size=self.tok.vocab_size, pad_id=self.tok.pad_id
            )
            params = load_file(folder / "model.safetensors")
            net.load_state_dict(
                {k[6:]: v for k, v in params.items() if k.startswith("model.")}
            )
        elif name in ("f5", "dhee"):
            # Import just the inference modules. The upstream package initializer
            # also imports training code and its optional distributed dependencies.
            for package in ("f5_tts", "f5_tts.model"):
                pkg = types.ModuleType(package)
                pkg.__path__ = [str(ROOT / "f5" / package.replace(".", "/"))]
                sys.modules.setdefault(package, pkg)
            from f5_tts.model.backbones.dit import DiT
            from f5_tts.model.cfm import CFM

            chars = (
                (ROOT / "f5/checkpoints/vocab.txt")
                .read_text(encoding="utf8")
                .splitlines()
            )
            vocab = {c: i for i, c in enumerate(chars)}
            net = CFM(
                transformer=DiT(
                    dim=1024,
                    depth=22,
                    heads=16,
                    ff_mult=2,
                    text_dim=512,
                    conv_layers=4,
                    text_num_embeds=len(chars),
                    mel_dim=100,
                ),
                vocab_char_map=vocab,
            )
            params = {
                k.replace("_orig_mod.", ""): v
                for k, v in load_file(ROOT / name / "model.safetensors").items()
            }
            for module, prefix in ((net, "ema_model."), (self.vocoder, "vocoder.")):
                module.load_state_dict(
                    {
                        k[len(prefix) :]: v
                        for k, v in params.items()
                        if k.startswith(prefix)
                    }
                )
        else:
            raise ValueError(name)
        self.net = net.to(device).eval()
        self.vocoder.to(device)

    @torch.inference_mode()
    def speak(self, ref, transcript, text, steps, seconds, seed=42):
        # The same requested output duration for each model avoids estimating
        # cross-script speaking rates from bytes, which overcounts Indian scripts.
        frames = round(seconds * RATE / 256)
        torch.manual_seed(seed)
        wave = ref.unsqueeze(0).to(self.device)
        wave = wave * (0.1 / wave.square().mean().sqrt().clamp_min(1e-6))
        cond = self.vocoder.feature_extractor(wave).transpose(1, 2)
        if self.name == "dh":
            ids = self.tok.texts_to_token_ids
            feat, *_ = self.net.sample(
                tokens=ids([text]),
                prompt_tokens=ids([transcript]),
                prompt_features=cond * 0.1,
                prompt_features_lens=torch.tensor([cond.shape[1]], device=self.device),
                features_lens=torch.tensor([frames], device=self.device),
                duration="real",
                t_shift=0.5,
                num_step=steps,
                guidance_scale=1.0,
            )
            feat = feat * 10
        else:
            feat, _ = self.net.sample(
                cond=cond,
                text=[transcript.strip() + " " + text],
                duration=cond.shape[1] + frames,
                steps=steps,
                cfg_strength=2.0,
                sway_sampling_coef=-1,
            )
            feat = feat[:, cond.shape[1] :]
        result = self.vocoder.decode(feat.transpose(1, 2).float())[0].cpu().numpy()
        if not np.isfinite(result).all() or np.max(np.abs(result)) < 1e-4:
            raise ValueError("Invalid audio")
        return result / max(1, float(np.max(np.abs(result))))
