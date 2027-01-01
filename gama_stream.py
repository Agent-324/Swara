"""Incremental inference for the Thanushttk/gama NeMo checkpoint."""
import re
from pathlib import Path
import hashlib
import math
import tarfile

import numpy as np
import torch
import torch.nn.functional as F
import yaml


CHECKSUM = "1f0949f560f3e14b80b77fa0f483aa480ef23abecc198508b73e337fdad84eb0"
PROMPTS = {"auto": 101, "en": 0, "hi": 6, "ta": 39, "ml": 44}
SCRIPTS = {"hi": r"[ऀ-ॿ]", "ml": r"[ഀ-ൿ]", "ta": r"[஀-௿]"}


def recent_script(text):
    """One-turn hint only. Ignore ambiguous, very short or all-Latin transcripts."""
    counts = {code: len(re.findall(pattern, text)) for code, pattern in SCRIPTS.items()}
    first, second, _ = sorted(counts, key=counts.get, reverse=True)
    if counts[first] >= 6 and counts[first] >= 3 * counts[second]:
        return first
    return None


def supported_opening(previous, hint, candidate, original):
    """Require current acoustic and lexical evidence before trusting call context."""
    if not hint or previous != hint[0] or previous not in ("ml", "ta"):
        return False
    prefix = hint[1].split()
    words = candidate.split()
    return bool(len(prefix) >= 3 and len(words) >= 3 and len(prefix[0]) >= 3
                and words[0] == prefix[0] and re.search(SCRIPTS[previous], words[0])
                and re.fullmatch(r"[ऀ-ॿ\s.,?!]+", original))


def keeps_english(original, candidate):
    """Existing English words must occur in order, including repeated words."""
    words = iter(re.findall("[a-z0-9]+", candidate.lower()))
    return all(word in words for word in re.findall("[a-z0-9]+", original.lower()))


def aligned_opening(text, native, pattern):
    """Replace only a corrupt prefix when both decoders agree on its boundary."""
    words = text.split()
    prefix = native.split()
    if len(prefix) < 3 or not all(re.fullmatch(pattern + "+", word) for word in prefix):
        return text
    anchor = prefix[-1]
    if len(anchor) < 6 or words.count(anchor) != 1 or prefix.count(anchor) != 1:
        return text
    boundary = words.index(anchor) + 1
    if abs(boundary - len(prefix)) > 1:
        return text
    damaged = words[:boundary - 1]
    if not all(re.fullmatch("[ऀ-ॿഀ-ൿ஀-௿]+", word) for word in damaged):
        return text
    # Multiple within-word script collisions distinguish corruption from a switch.
    if sum(bool(re.search(pattern, w) and re.search("[ऀ-ॿ]", w)) for w in damaged) < 2:
        return text
    return " ".join(prefix + words[boundary:])


def repair_opening(candidate, native, pattern):
    """Align the two decoders using shared native words around a damaged prefix."""
    words, prefix = candidate.split(), native.split()
    # A broken first word can be replaced if both following words match exactly.
    if (len(words) >= 3 and len(prefix) >= 3 and words[1:3] == prefix[1:3]
            and re.search("[ऀ-ॿ]", words[0]) and re.search(pattern, words[0])
            and all(re.search(pattern, word) for word in prefix[:3])):
        return " ".join([prefix[0]] + words[1:])
    english = [i for i, word in enumerate(words) if re.fullmatch("[A-Za-z]+", word)]
    if len(english) != 1:
        return candidate
    i = english[0]
    if i < 2 or i + 2 >= len(words) or not all(re.search("[ऀ-ॿ]", w) for w in words[:i]):
        return candidate
    following = "".join(re.findall(pattern, words[i + 1]))
    anchor = words[i + 2]
    if len(following) < 3 or len(anchor) < 3 or prefix.count(anchor) != 1:
        return candidate
    j = prefix.index(anchor)
    if j < 4 or not prefix[j - 1].startswith(following[:3]) or abs(j - i - 2) > 1:
        return candidate
    return " ".join(prefix[:j - 2] + [words[i]] + prefix[j - 1:j] + words[i + 2:])


def causal_mask(count, device, dtype):
    """Each row sees the same 56 previous states as sequential single-frame inference."""
    row = torch.arange(count, device=device)[:, None]
    col = torch.arange(56 + count, device=device)[None, :]
    mask = torch.zeros((1, count, 56 + count), device=device, dtype=dtype)
    return mask.masked_fill((col < row) | (col > row + 56), -torch.inf)


class Gama:
    def __init__(self, device="cuda"):
        path = Path(__file__).parent / "gama/model.nemo"
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != CHECKSUM:
                raise ValueError("Incomplete or unexpected Gama checkpoint")
        with tarfile.open(path) as archive:
            config = yaml.safe_load(archive.extractfile("./model_config.yaml"))
            self.labels = config["labels"]
            weights = torch.load(archive.extractfile("./model_weights.ckpt"),
                                 map_location="cpu", weights_only=True)
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        # The predictor and the feature extractor own their tensors separately.
        prefix = "decoder.prediction.dec_rnn.lstm."
        self.weights = {k: v.to(device, dtype=self.dtype) for k, v in weights.items()
                        if not k.startswith((prefix, "preprocessor.featurizer."))}
        self.window = weights["preprocessor.featurizer.window"].to(device)
        self.filters = weights["preprocessor.featurizer.fb"].to(device).squeeze(0)
        self.predictor = torch.nn.LSTM(640, 640, 2, batch_first=True)
        self.predictor.load_state_dict({k.removeprefix(prefix): v for k, v in weights.items()
                                        if k.startswith(prefix)})
        self.predictor.to(device, dtype=self.dtype).eval()
        # Relative positions for a 56-frame history plus current chunk.
        angles = torch.arange(-14, 71, device=device)[:, None] * torch.exp(
            torch.arange(0, 1024, 2, device=device) * (-math.log(10000) / 1024))
        positions = torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(1).to(self.dtype)
        self.positions = [self.linear(positions, f"encoder.layers.{i}.self_attn.linear_pos")
                          .view(-1, 8, 128).transpose(0, 1) for i in range(24)]
        # Attention only needs the projected positions after initialization.
        for i in range(24):
            key = f"encoder.layers.{i}.self_attn.linear_pos"
            del self.weights[key + ".weight"]
            self.weights.pop(key + ".bias", None)
        self.graphs = {}

    @torch.inference_mode()
    def prepare_graph(self):
        """Capture one live packet and the ten-frame final silence separately."""
        for count in (1, 10):
            self._capture(count)

    def _capture(self, count):
        scratch = Stream(self, chunk=1)
        mask = causal_mask(count, self.device, self.dtype)
        scratch.mask = mask.clone()
        features = torch.zeros(1, count, 1024, device=self.device, dtype=self.dtype)
        for i in range(24):
            key = f"encoder.layers.{i}."
            scratch.cache[key + "self_attn"] = tuple(
                features.new_zeros(8, 56, 128) for _ in range(2))
            scratch.cache[key + "conv"] = features.new_zeros(1, 1024, 8)
        inputs = scratch.cache.copy()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                scratch.cache = inputs.copy()
                scratch.encode(features)
        torch.cuda.current_stream().wait_stream(side)
        scratch.cache = inputs.copy()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = scratch.encode(features)
        self.graphs[count] = (graph, features, mask, inputs, scratch, output)

    def step(self, stream, x):
        if not self.graphs or stream.chunk != 1:
            return stream.encode(x)
        count = x.size(1)
        graph, features, mask, inputs, scratch, output = self.graphs[count]
        features.copy_(x)
        scratch.mask.copy_(mask)
        scratch.mask[:, :, :max(0, 56 - stream.steps)] = -torch.inf
        for key, dest in inputs.items():
            if key not in stream.cache:
                stream.cache[key] = (tuple(torch.zeros_like(t) for t in dest)
                                     if isinstance(dest, tuple) else torch.zeros_like(dest))
            source = stream.cache[key]
            if isinstance(dest, tuple):
                for a, b in zip(dest, source):
                    a.copy_(b)
            else:
                dest.copy_(source)
        graph.replay()
        for key, source in scratch.cache.items():
            dest = stream.cache[key]
            if isinstance(dest, tuple):
                for a, b in zip(dest, source):
                    a.copy_(b)
            else:
                dest.copy_(source)
        stream.steps += count
        return output

    def linear(self, x, key):
        return F.linear(x, self.weights[key + ".weight"], self.weights.get(key + ".bias"))

    def norm(self, x, key):
        return F.layer_norm(x, (1024,), self.weights[key + ".weight"], self.weights[key + ".bias"])

    def frontend(self, audio):
        signal = F.pad(audio[1:] - 0.97 * audio[:-1], (1, 0))
        signal[0] = audio[0]
        spectrum = torch.stft(signal, 512, 160, 400, self.window, return_complex=True,
                              pad_mode="constant")
        x = (self.filters @ spectrum.abs().square() + 2 ** -24).log()
        x = x.T[None, None].to(self.dtype)
        for i in (0, 2, 3, 5, 6):
            key = f"encoder.pre_encode.conv.{i}"
            stride = 2 if i in (0, 2, 5) else 1
            if stride == 2:
                x = F.pad(x, (2, 1, 2, 1))
            x = F.conv2d(x, self.weights[key + ".weight"], self.weights[key + ".bias"],
                         stride=stride, groups=256 if i in (2, 5) else 1)
            if i in (0, 3, 6):
                x = F.relu(x)
        return self.linear(x.transpose(1, 2).flatten(2), "encoder.pre_encode.out")


class Stream:
    """A single caller's bounded attention, convolution and prediction state."""
    def __init__(self, model, language="auto", chunk=4):
        self.model = model
        self.chunk = chunk
        self.prompt = torch.zeros(1, 1, 128, device=model.device, dtype=model.dtype)
        self.prompt[..., PROMPTS[language]] = 1
        self.cache = {}
        self.mask = None
        self.steps = 0
        self.audio = torch.empty(0, device=model.device)
        self.history = 0
        self.state = None
        self.prediction = None
        self.tokens = []
        self.token_frames = []
        self.decoded_frames = 0
        self.detected = None
        self.language = language
        self.encoded = []
        self.log_probs = []
        self.opening = []
        self.preview = ""
        self.opening_hint = None
        self.previous_script = None

    def attention(self, x, layer, key):
        model = self.model
        def project(name):
            return model.linear(x, key + ".linear_" + name).view(-1, 8, 128).transpose(0, 1)
        query = project("q")
        keys, values = project("k"), project("v")
        if key in self.cache:
            old_keys, old_values = self.cache[key]
            keys = torch.cat((old_keys, keys), dim=1)
            values = torch.cat((old_values, values), dim=1)
        self.cache[key] = keys[:, -56:], values[:, -56:]
        count = x.size(1)
        offset = keys.size(1) - count
        idx = (14 + offset + torch.arange(count, device=x.device)[:, None]
               - torch.arange(keys.size(1), device=x.device))
        content = (query + model.weights[key + ".pos_bias_u"][:, None]) @ keys.transpose(1, 2)
        relative = (query + model.weights[key + ".pos_bias_v"][:, None]) @ model.positions[layer].transpose(1, 2)
        scores = content + relative.gather(2, idx.expand(8, -1, -1))
        if self.mask is not None:
            scores = scores + self.mask
        context = (scores / math.sqrt(128)).softmax(-1) @ values
        return model.linear(context.transpose(0, 1).reshape(1, count, 1024), key + ".linear_out")

    def convolution(self, x, key):
        model = self.model
        def pointwise(data, name):
            return F.linear(data, model.weights[key + "." + name + ".weight"].squeeze(-1))
        x = F.glu(pointwise(x, "pointwise_conv1"), dim=-1).transpose(1, 2)
        x = torch.cat((self.cache[key], x), dim=-1) if key in self.cache else F.pad(x, (8, 0))
        self.cache[key] = x[:, :, -8:]
        x = F.conv1d(x, model.weights[key + ".depthwise_conv.weight"], groups=1024)
        x = model.norm(x.transpose(1, 2), key + ".batch_norm")
        return pointwise(F.silu(x), "pointwise_conv2")

    def encode(self, x):
        model = self.model
        for i in range(24):
            key = f"encoder.layers.{i}."
            for number in ("1", "2"):
                ff = key + "feed_forward" + number
                y = model.norm(x, key + "norm_feed_forward" + number)
                y = F.silu(model.linear(y, ff + ".linear1"))
                x = x + 0.5 * model.linear(y, ff + ".linear2")
                if number == "1":
                    x = x + self.attention(model.norm(x, key + "norm_self_att"), i, key + "self_attn")
                    x = x + self.convolution(model.norm(x, key + "norm_conv"), key + "conv")
            x = model.norm(x, key + "norm_out")
        return x

    def project_prompt(self, x):
        model = self.model
        x = torch.cat((x, self.prompt.expand(1, x.size(1), -1)), dim=-1)
        x = model.linear(F.relu(model.linear(x, "prompt_kernel.0")), "prompt_kernel.2")
        return model.linear(x, "joint.enc")[0]

    @torch.inference_mode()
    def finish(self):
        """Retry script conflicts using cached acoustic features."""
        silence = torch.zeros(12800, device=self.model.device)
        if self.chunk == 1 and self.model.graphs and self.audio.numel() == self.history:
            # No future speech is needed. Process the entire causal tail in one GPU launch.
            frames = self.model.frontend(torch.cat((self.audio, silence)))
            start = self.history // 1280
            encoded = self.model.step(self, frames[:, start:start + 10])
            if self.language == "auto":
                self.encoded.append(encoded.clone())
            self.decode(encoded)
            text = self.text()
        else:
            text = self.push(silence, final=True)
        if self.language != "auto" or not self.encoded:
            return text
        scripts = SCRIPTS
        frame_count = sum(x.size(1) for x in self.encoded) - 10
        # A single word clipped by hang-up has less acoustic context than a full turn.
        clipped = frame_count <= 10 and self.previous_script in ("ml", "ta")
        if (frame_count <= 19 and re.fullmatch(r"[ऀ-ॿ]+(?: [ऀ-ॿ]+)?", text)
                and self.confidence() < (-0.16 if clipped else -0.24)):
            return self.short_reply(text)

        def mixed(word):
            return sum(bool(re.search(pattern, word)) for pattern in scripts.values()) > 1

        broken = any(mixed(word) for word in re.findall(r"[ऀ-ॿഀ-ൿ஀-௿]+", text))
        hint = self.opening_hint[0] if self.opening_hint and frame_count <= 80 else None
        conflict = hint and re.search(scripts["hi"], text)
        if not broken and not conflict:
            return text
        if broken and hint:
            repaired = aligned_opening(text, self.opening_hint[1], scripts[hint])
            if repaired != text:
                self.detected = hint
                return repaired
        encoded = torch.cat(self.encoded, dim=1)
        baseline = self.confidence()
        best = -math.inf
        selected = text
        for code in sorted(scripts, key=lambda c: c != hint):
            pattern = scripts[code]
            if not (conflict and code == hint) and not (broken and re.search(pattern, text)):
                continue
            branch = Stream(self.model, code)
            branch.decode(encoded)
            candidate = branch.text()
            score = branch.confidence()
            corroborated = code == hint and (broken or not re.search(pattern, text))
            if corroborated and mixed(candidate):
                candidate = repair_opening(candidate, self.opening_hint[1], pattern)
            # Allow a near-tie for a broken word when the target script is already present.
            margin = -0.015 if broken and code in ("ta", "ml") and re.search(pattern, text) else 0.08
            if corroborated:
                margin = -0.065
                if baseline < -0.30 and supported_opening(
                        self.previous_script, self.opening_hint, candidate, text):
                    margin = -0.18
            if (score > max(best, baseline + margin) and len(candidate) >= 0.7 * len(text)
                    and re.search(pattern, candidate) and not mixed(candidate)
                    and keeps_english(text, candidate)):
                selected, best, self.detected = candidate, score, code
                if corroborated:
                    break
        return selected

    def short_reply(self, text):
        """Compare ambiguous Devanagari drafts with alternate readings of the same audio."""
        encoded = torch.cat(self.encoded, dim=1)
        baseline = self.confidence()

        def read(code):
            branch = Stream(self.model, code)
            branch.decode(encoded)
            return branch.text(), branch.confidence()

        _, hindi = read("hi")
        if self.previous_script in ("ml", "ta"):
            native, score = read(self.previous_script)
            if (re.fullmatch(SCRIPTS[self.previous_script] + r"+(?: " + SCRIPTS[self.previous_script] + r"+)?", native)
                    and score >= baseline - 0.10 and score >= hindi - 0.10):
                self.detected = self.previous_script
                return native
        # Avoid translating a clear Hindi reply just because the call started in English.
        if self.previous_script != "hi" and len(text.split()) == 1:
            english, score = read("en")
            if (re.fullmatch(r"[A-Za-z]+(?:['’][A-Za-z]+)?", english)
                    and score >= baseline + 0.20 and score >= hindi - 0.02):
                self.detected = "en"
                return english
        return text

    def confidence(self):
        return torch.stack(self.log_probs).mean().item() if self.log_probs else -math.inf

    def predict(self, token=None):
        embedding = self.model.weights["decoder.prediction.embed.weight"]
        vector = embedding.new_zeros(640) if token is None else embedding[token]
        output, self.state = self.model.predictor(vector.view(1, 1, -1), self.state)
        self.prediction = self.model.linear(output[0, 0], "joint.pred")

    def decode(self, encoded):
        model = self.model
        if self.prediction is None:
            self.predict()
        for frame in self.project_prompt(encoded):
            self.decoded_frames += 1
            for _ in range(10):
                logits = model.linear(F.relu(frame + self.prediction), "joint.joint_net.2")
                token = logits.argmax().item()
                if token == len(model.labels):
                    break
                self.log_probs.append(logits.float().log_softmax(-1)[token].clone())
                label = model.labels[token]
                if label.startswith("<") and label.endswith(">"):
                    if "-" in label:
                        self.detected = label[1:-1].split("-")[0]
                else:
                    self.tokens.append(label)
                    self.token_frames.append(self.decoded_frames - 1)
                self.predict(token)

    def text(self):
        return "".join(self.tokens).replace("▁", " ").strip()

    @torch.inference_mode()
    def word_vectors(self):
        """Pool the encoder states around each word's transducer emissions."""
        if not self.encoded or not self.tokens:
            return [], []
        spans = []
        boundary = True
        for piece, frame in zip(self.tokens, self.token_frames):
            for char in piece.replace("▁", " "):
                if char.isspace():
                    boundary = True
                elif boundary:
                    spans.append([frame, frame])
                    boundary = False
                else:
                    spans[-1][1] = frame
        if not spans:
            return [], []
        states = torch.cat(self.encoded, dim=1)[0].float()
        vectors = torch.stack([states[max(0, a-1):b+2].mean(0) for a, b in spans])
        return self.text().split(), F.normalize(vectors, dim=1).cpu().numpy()

    def live_frame(self, samples, final=False):
        """Process one 80 ms packet. Only the continuous decoder can finalize text."""
        text = self.push(samples, final)
        if final:
            return self.finish()
        if self.model.device == "cpu":
            return text
        if text:
            # Keep a longer matching draft visible until the continuous decoder catches up.
            if self.preview.startswith(text):
                return self.preview
            self.preview = ""
            self.opening.clear()
            return text
        if not self.preview and len(self.opening) < 9:
            self.opening.append(samples.copy())
            count = len(self.opening)
            if count in (5, 9):
                # A separate full-context pass can emit before the causal model.
                # No speculative predictions or caches enter the main stream.
                audio = np.zeros(14 * 1280, dtype=np.float32)
                audio[:count * 1280] = np.concatenate(self.opening)
                probe = Stream(self.model, self.language, chunk=14)
                candidate = probe.push(audio).split()
                if candidate and len(candidate[0]) >= 2 and probe.confidence() >= -0.24:
                    self.preview = candidate[0]
        return self.preview

    @torch.inference_mode()
    def push(self, samples, final=False):
        model = self.model
        self.audio = torch.cat((self.audio, torch.as_tensor(samples, device=model.device)))
        # Each output covers 80 ms. Retain 240 ms for the causal subsampler.
        while self.audio.numel() > self.history:
            remaining = self.audio.numel() - self.history
            if not final and remaining < self.chunk * 1280:
                break
            count = min(self.chunk, math.ceil(remaining / 1280))
            end = self.history + count * 1280
            start = self.history // 1280
            frames = model.frontend(self.audio[:end])[:, start:start + count]
            self.history = min(end, 3840)
            self.audio = self.audio[end - self.history:].clone()
            encoded = model.step(self, frames)
            if self.language == "auto":
                self.encoded.append(encoded.clone())
            self.decode(encoded)
        return self.text()
