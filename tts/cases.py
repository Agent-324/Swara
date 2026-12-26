"""Original Swara call prompts and their parallel translations. No speaker data."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / ".asr-panel/tts"
LANGS = ("en", "ml", "ta", "hi")
# Ordered English, Malayalam, Tamil, Hindi. Numbers are spelled out for synthesis.
LINES = {
    2: (
        "I sent you the link, but please don't open it now.",
        "ഞാൻ ലിങ്ക് അയച്ചിട്ടുണ്ട്, പക്ഷേ ഇപ്പോൾ തുറക്കരുത്.",
        "லிங்க் அனுப்பிட்டேன், ஆனா இப்போ திறக்காதே.",
        "मैंने लिंक भेज दिया है, लेकिन अभी मत खोलना।",
    ),
    3: (
        "Book the cab only after you arrive.",
        "നീ എത്തിയാൽ മാത്രം ക്യാബ് ബുക്ക് ചെയ്താൽ മതി.",
        "நீ வந்த பிறகுதான் கார் புக் பண்ணு.",
        "तुम पहुँचने के बाद ही कैब बुक करना।",
    ),
    5: (
        "Tomorrow's meeting isn't cancelled. It'll be online.",
        "നാളത്തെ മീറ്റിംഗ് റദ്ദാക്കിയിട്ടില്ല. ഓൺലൈനിലാണ്.",
        "நாளைக்கு மீட்டிங் ரத்தாகல, ஆன்லைன்ல நடக்கும்.",
        "कल की मीटिंग रद्द नहीं हुई है। ऑनलाइन होगी।",
    ),
    7: (
        "Send the file only after Ravi arrives.",
        "രവി വന്നിട്ട് മാത്രം ഫയൽ അയക്കൂ.",
        "ரவி வந்த பிறகுதான் ஃபைலை அனுப்பு.",
        "रवि के आने के बाद ही फ़ाइल भेजना।",
    ),
    9: (
        "Don't cancel today's order. Just change the address.",
        "ഇന്നത്തെ ഓർഡർ റദ്ദാക്കണ്ട. വിലാസം മാത്രം മാറ്റണം.",
        "இன்றைய ஆர்டரை ரத்து செய்யாதே. முகவரியை மட்டும் மாற்று.",
        "आज का ऑर्डर कैंसिल मत करना, सिर्फ़ पता बदलना है।",
    ),
    10: (
        "I sent a hundred and fifty rupees, not five hundred.",
        "ഞാൻ അയച്ചത് നൂറ്റമ്പത് രൂപയാണ്, അഞ്ഞൂറല്ല.",
        "நான் அனுப்பியது நூற்றைம்பது ரூபாய், ஐந்நூறு இல்லை.",
        "मैंने एक सौ पचास रुपये भेजे थे, पाँच सौ नहीं।",
    ),
    13: (
        "Please don't share my number with anyone.",
        "ദയവായി എന്റെ നമ്പർ ആർക്കും കൊടുക്കരുത്.",
        "என் நம்பரை யாருக்கும் கொடுக்காதீங்க.",
        "कृपया मेरा नंबर किसी को मत देना।",
    ),
    14: (
        "I'll call you back after the class ends.",
        "ക്ലാസ് കഴിഞ്ഞാൽ ഞാൻ തിരിച്ചു വിളിക്കാം.",
        "வகுப்பு முடிஞ்சதும் திரும்பக் கூப்பிடுறேன்.",
        "क्लास खत्म होने पर मैं वापस फोन करूँगा।",
    ),
}


def panel():
    with (ROOT.parents[1] / "translation/calls.tsv").open(encoding="utf-8-sig") as f:
        cases = list(csv.DictReader(f, delimiter="\t"))
    for i, targets in LINES.items():
        row = cases[i - 1]
        file = ROOT.parent / (
            "cloud/synthetic-" + str(i) + ".wav"
            if i < 13
            else "live-mt/en-" + str(i) + ".wav"
        )
        prompt = row["current"].replace("150", "एक सौ पचास").replace("500", "पाँच सौ")
        for lang, target in zip(LANGS, targets, strict=True):
            if row["source"] != lang:
                yield f"{i}-{lang}", file, prompt, target
    for mode in ("slow", "fast"):
        for lang, target in zip(LANGS, LINES[2], strict=True):
            yield f"{mode}-{lang}", ROOT / f"refs/{mode}.wav", LINES[2][0], target
