"""Conservative script repairs for English mixed with Tamil or Malayalam."""
import re
import unicodedata

from mixed_transcript import consonants


NATIVE = {"ta": r"[஀-௿]", "ml": r"[ഀ-ൿ]"}
DEV = r"[ऀ-ॿ]"
LATIN = re.compile(r"[a-zA-Z]+(?:['’][a-zA-Z]+)*")
INDIC_WORD = re.compile(r"[஀-௿ഀ-ൿ]+")

# Whole forms only. Avoid fuzzy substitutions, especially inside names.
# A suffix attached to a borrowed word must be explicitly represented.
SPELLINGS = {
    "meeting": "மீட்டிங் മീറ്റിംഗ് മീറ്റിങ്",
    "link": "லிங்க் ലിങ്ക്",
    "call": "കോൾ",
    "phone": "ஃபோன் போன் ഫോൺ",
    "online": "ஆன்லைன் ഓൺലൈൻ",
    "offline": "ஆஃப்லைன்",
    "message": "மெசேஜ் മെസേജ്",
    "email": "ஈமெயில் ഇമെയിൽ",
    "file": "ஃபைல் ഫയൽ",
    "video": "வீடியோ വീഡിയോ",
    "audio": "ஆடியோ ഓഡിയോ",
    "mute": "மியூட் மியூட்டு മ്യൂട്ട്",
    "unmute": "அன்மியூட் അൺമ്യൂട്ട്",
    "echo": "எக்கோ எகோ എക്കോ",
    "speaker": "ஸ்பீக்கர் സ്പീക്കർ",
    "network": "நெட்வொர்க்",
    "signal": "சிக்னல் സിഗ്നൽ",
    "project": "ப்ராஜெக்ட் புராஜெக்ட் പ്രോജക്ട് പ്രോജക്റ്റ്",
    "presentation": "பிரசன்டேஷன் പ്രസന്റേഷൻ",
    "report": "ரிப்போர்ட் റിപ്പോർട്ട്",
    "class": "கிளாஸ் ക്ലാസ്",
    "college": "காலேஜ் കോളേജ്",
    "lunch": "லஞ்ச் ലഞ്ച്",
    "ma'am": "மேம் മാം",
    "coffee": "காபி കോഫി",
    "method": "மெத்தட் മെത്തേഡ്",
    "methodலயும்": "மெத்தட்லயும்",
    "start": "ஸ்டார்ட் സ്റ്റാർട്ട്",
    "person": "பர்சன் பெர்சன் പേഴ്സൺ",
    "rulingல": "ரூலிங்ல",
    "example": "எக்ஸாம்பிள் എക്സാമ്പിൾ",
    "examples": "எக்ஸாம்பிள்ஸ் എക്സാമ്പിൾസ്",
    "positive": "பாசிட்டிவ் പോസിറ്റീവ്",
    "impact": "இம்பாக்ட் ഇംപാക്ട് ഇമ്പാക്ട്",
    "star": "ஸ்டார் സ്റ്റാർ",
    "novel": "நாவல் നോവൽ",
    "novelുകൾ": "നോവലുകൾ",
    "cinema": "சினிமா സിനിമ",
    "cinemaകൾ": "സിനിമകൾ",
    "cinemaകളും": "സിനിമകളും",
    "action": "ஆக்ஷன் ആക്ഷൻ",
    "movie": "மூவி മൂവി",
    "movieന്ന്": "മൂവിന്ന്",
}
FORMS = {form: word for word, forms in SPELLINGS.items() for form in forms.split()}


def written_languages(text):
    """Return script evidence in reading order, without guessing from a prompt."""
    found = {}
    for char in text:
        if not char.isalpha():
            continue
        for code, low, high in (("ta","஀","௿"), ("ml","ഀ","ൿ"), ("hi","ऀ","ॿ"),
                                ("en","A","Z"), ("en","a","z")):
            if low <= char <= high:
                found[code] = None
                break
    return list(found)


def english_forms(text):
    """Preserve the original if there is no surrounding native speech."""
    tokens = list(INDIC_WORD.finditer(text))
    if not any(m.group() not in FORMS for m in tokens):
        return text
    def render(m):
        start, end = m.span()
        if (start and text[start-1].isalnum()) or (end < len(text) and text[end].isalnum()):
            return m.group()
        return FORMS.get(unicodedata.normalize("NFC", m.group()), m.group())
    return INDIC_WORD.sub(render, text)


def matches_loanword(form, english):
    equivalent = FORMS.get(form)
    if equivalent:
        return equivalent in (english, english+"s")
    skeleton = consonants(english).replace("f", "p").replace("x", "ks")
    return len(skeleton) >= 3 and consonants(form) in (skeleton, skeleton+"s")


def opening_name(text, hint, *, draft=False):
    """Apply an already available acoustic spelling to a matching isolated prefix."""
    if not hint or hint[0] not in NATIVE or not re.match(DEV, text):
        return text
    code, native = hint
    alt = native.split()
    first, _, rest = text.partition(" ")
    if (len(alt) < 2 or not all(re.fullmatch(NATIVE[code] + "+", w) for w in alt[:2])
            or not re.fullmatch(DEV+"+", first)
            or set(written_languages(rest)) - {code, "en"}):
        return text
    if not draft and sum(bool(re.search(NATIVE[code], w)) for w in rest.split()) < 2:
        return text
    if draft and rest and not re.search(NATIVE[code], rest):
        return text
    sound = consonants(first)
    if len(sound) >= 2 and sound == consonants(alt[0]):
        return alt[0] + text[len(first):]
    return text


def repair_script(text, hint):
    """Use an independent acoustic reading only with matching sound boundaries."""
    if not hint or hint[0] not in NATIVE or not re.search(DEV, text):
        return text
    code, native = hint
    words, alt = text.split(), native.split()
    if len(alt) < 3 or not all(re.fullmatch(NATIVE[code] + "+", w) for w in alt):
        return text
    if any(c not in ("en", "hi", code) for c in written_languages(text)):
        return text
    # A name alone is sometimes rendered in Devanagari before a native sentence.
    if re.match(DEV, text):
        return opening_name(text, hint)
    # Whole suffix in the wrong script. Require known borrowed-word anchors
    # around the error and preserve every Latin token, in order.
    if re.search(NATIVE[code], text) or any(c.isdigit() for c in text):
        return text
    prefix = 0
    while prefix < len(words) and LATIN.fullmatch(words[prefix]):
        prefix += 1
    if not 0 < prefix < len(alt) - 1:
        return text
    anchors = [w.lower() for w in words[prefix:] if LATIN.fullmatch(w)]
    if not anchors or not matches_loanword(alt[prefix-1], words[prefix-1].lower()):
        return text
    candidate = list(alt)
    candidate[:prefix] = words[:prefix]
    for word in anchors:
        hits = [i for i in range(prefix, len(alt))
                if matches_loanword(alt[i], word)]
        if len(hits) != 1:
            return text
        candidate[hits[0]] = word
    result = " ".join(candidate)
    return result if LATIN.findall(result.lower()) == LATIN.findall(text.lower()) else text
