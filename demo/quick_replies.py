"""Small nearest-neighbour intent model for optional, human-selected text replies."""

import unicodedata

LANGS = ("en", "ml", "ta", "hi")
# Aligned phrases let the recipient see exactly what the sender selected.
REPLIES = {
    "hello": ("Hello!", "ഹലോ!", "வணக்கம்!", "नमस्ते!"),
    "well": (
        "I'm fine, thanks.",
        "സുഖമാണ്, നന്ദി.",
        "நலமாக இருக்கிறேன், நன்றி.",
        "मैं ठीक हूँ, धन्यवाद।",
    ),
    "you": ("How about you?", "നിങ്ങൾക്കോ?", "நீங்கள் எப்படி இருக்கிறீர்கள்?", "और आप?"),
    "yes": ("I can hear you.", "എനിക്ക് കേൾക്കാം.", "எனக்குக் கேட்கிறது.", "मुझे सुनाई दे रहा है।"),
    "no": (
        "I can't hear you clearly.",
        "വ്യക്തമായി കേൾക്കുന്നില്ല.",
        "தெளிவாகக் கேட்கவில்லை.",
        "साफ़ सुनाई नहीं दे रहा है।",
    ),
    "welcome": ("You're welcome.", "സന്തോഷം.", "மகிழ்ச்சி.", "आपका स्वागत है।"),
    "bye": ("See you later!", "പിന്നെ കാണാം!", "பிறகு சந்திப்போம்!", "फिर मिलेंगे!"),
    "wait": ("One moment, please.", "ഒരു നിമിഷം.", "ஒரு நிமிடம்.", "एक मिनट, कृपया।"),
    "ready": ("I'm ready.", "ഞാൻ തയ്യാറാണ്.", "நான் தயார்.", "मैं तैयार हूँ।"),
}
EXAMPLES = {
    ("hello",): ("hello", "hi", "ഹലോ", "നമസ്കാരം", "வணக்கம்", "ஹலோ", "नमस्ते", "हैलो"),
    ("well", "you"): (
        "how are you",
        "സുഖമാണോ",
        "എങ്ങനെയുണ്ട്",
        "எப்படி இருக்கிறீர்கள்",
        "எப்படி இருக்கீங்க",
        "आप कैसे हैं",
        "कैसे हो",
    ),
    ("yes", "no"): (
        "can you hear me",
        "am i audible",
        "കേൾക്കുന്നുണ്ടോ",
        "എന്നെ കേൾക്കാമോ",
        "എന്റെ ശബ്ദം കേൾക്കുന്നുണ്ടോ",
        "கேட்கிறதா",
        "என் குரல் கேட்கிறதா",
        "கேக்குதா",
        "मेरी आवाज़ आ रही है",
        "क्या आप मुझे सुन सकते हैं",
    ),
    ("welcome",): (
        "thanks",
        "thank you",
        "thank you so much",
        "നന്ദി",
        "നന്ദി ഉണ്ട്",
        "நன்றி",
        "धन्यवाद",
        "शुक्रिया",
    ),
    ("bye",): (
        "bye",
        "goodbye",
        "see you later",
        "പിന്നെ കാണാം",
        "വിട",
        "பிறகு சந்திப்போம்",
        "பை",
        "फिर मिलेंगे",
        "अलविदा",
    ),
    ("ready", "wait"): (
        "are you ready",
        "shall we start",
        "തുടങ്ങാമോ",
        "തയ്യാറാണോ",
        "தொடங்கலாமா",
        "தயாரா",
        "तैयार हो",
        "शुरू करें",
    ),
}


def grams(text):
    cleaned = "".join(
        c if c.isalpha() or unicodedata.category(c).startswith("M") else " "
        for c in unicodedata.normalize("NFC", text.casefold())
    )
    s = " ".join(cleaned.split())
    padded = "  " + s + "  "
    return {padded[i : i + 3] for i in range(len(s) + 2)} if s else set()


INDEX = [
    (grams(example), choices)
    for choices, examples in EXAMPLES.items()
    for example in examples
]


def suggest(text):
    if len(text) > 100:
        return ()
    sample = grams(text)
    best, options = 0.68, ()
    for features, choices in INDEX:
        score = 2 * len(sample & features) / (len(sample) + len(features))
        if score > best:
            best, options = score, choices
    return options


def phrase(choice, language):
    return REPLIES[choice][LANGS.index(language)]
