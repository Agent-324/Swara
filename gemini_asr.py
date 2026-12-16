"""Phrase transcription through the Gemini Developer API."""
import base64
import io
import json
import wave
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np


_ENDPOINT = ("https://generativelanguage.googleapis.com/v1beta/models/"
             "gemini-transcribe-1:generateContent")
_LANGUAGES = {"en": "en-IN", "hi": "hi-IN", "ml": "ml-IN", "ta": "ta-IN"}


def language_hints(language):
    if language == "auto":
        return []
    if language == "india":
        return list(_LANGUAGES.values())
    if language == "en":
        return [_LANGUAGES["en"]]
    return [_LANGUAGES[language], _LANGUAGES["en"]]


class GeminiError(Exception):
    pass


def transcribe(samples, language, api_key):
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())

    config = {"mode": "VERBATIM"}
    if language != "auto":
        config["languageCodes"] = language_hints(language)
    body = {
        "contents": [{"role": "user", "parts": [{"inlineData": {
            "mimeType": "audio/wav", "data": base64.b64encode(audio.getvalue()).decode("ascii"),
        }}]}],
        "generationConfig": {"audioTranscriptionConfig": config},
    }
    request = Request(_ENDPOINT, json.dumps(body).encode(), {
        "Content-Type": "application/json", "x-goog-api-key": api_key,
    })
    try:
        with urlopen(request, timeout=12) as response:
            result = json.load(response)
    except HTTPError as error:
        if error.code == 429:
            raise GeminiError("Gemini quota reached. Select Gama to continue offline.") from None
        if error.code in (401, 403):
            raise GeminiError("Gemini access was denied. Check the API key and project access.") from None
        if error.code == 400:
            raise GeminiError("Gemini rejected the request. Check the API key or try Auto-detect.") from None
        raise GeminiError("Gemini transcription is temporarily unavailable.") from None
    except (URLError, TimeoutError, ValueError):
        raise GeminiError("Could not get a response from Gemini.") from None

    candidates = result.get("candidates") or []
    if not candidates:
        return ""
    parts = candidates[0].get("content", {}).get("parts", [])
    texts = [p.get("text") or p.get("audioTranscription", {}).get("text", "")
             for p in parts if not p.get("thought")]
    return " ".join(text.strip() for text in texts if text.strip())
