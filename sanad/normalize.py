"""Text normalisation for Arabic and English, including badly produced PDFs.

Arabic PDFs from cheap generators come out of `pdftotext` with bidi control
characters and with each right-to-left run mirrored. Both are stripped or
repaired here, so the same tokenizer serves a clean English page and a mirrored
Arabic one.
"""

import re
import unicodedata

BIDI_CONTROLS = dict.fromkeys(
    [0x061C, 0x200E, 0x200F] + list(range(0x202A, 0x202F)) + list(range(0x2066, 0x206A))
)

ARABIC_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")

ARABIC_RANGES = ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))


def is_arabic(char):
    code = ord(char)
    return any(low <= code <= high for low, high in ARABIC_RANGES)


def strip_controls(text):
    return (text or "").translate(BIDI_CONTROLS)


def unmirror(text):
    """Undo a right-to-left run that was drawn left to right.

    A PDF built without a shaping engine draws Arabic in visual order, so
    extraction gives each run backwards. Runs are reversed back; Latin and
    digits inside a run keep their own order.
    """
    out = []
    run = []
    for char in text:
        if is_arabic(char) or (run and char.isspace() and is_arabic(run[-1])):
            run.append(char)
            continue
        if run:
            out.append(_reverse_run("".join(run)))
            run = []
        out.append(char)
    if run:
        out.append(_reverse_run("".join(run)))
    return "".join(out)


DIGITS = re.compile(r"[0-9\u0660-\u0669\u06F0-\u06F9]+")


def _reverse_run(run):
    """Reverse a mirrored run, then put each number the right way round."""
    reversed_run = run[::-1]
    return DIGITS.sub(lambda match: match.group(0)[::-1], reversed_run)


def normalize_arabic(text):
    text = ARABIC_DIACRITICS.sub("", text)
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي").replace("ة", "ه")
    text = re.sub("[٠-٩]", lambda m: str(ord(m.group(0)) - 0x0660), text)
    text = re.sub("[۰-۹]", lambda m: str(ord(m.group(0)) - 0x06F0), text)
    return text


def clean(text):
    """The text as it should have been: no controls, no presentation forms."""
    return re.sub(r"[ \t]+", " ", unicodedata.normalize("NFKC", strip_controls(text or "")))


def from_pdf(text):
    """Extracted PDF text, repaired: controls stripped and mirrored runs undone."""
    return unmirror(clean(text))


TOKEN = re.compile(r"[0-9a-z]+|[\u0600-\u06FF]+", re.UNICODE)

STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "for", "on",
    "what", "which", "how", "when", "who", "does", "do", "it", "its", "with",
    "في", "من", "على", "عن", "الى", "إلى", "ما", "هو", "هي", "هل", "و", "او",
    "أو", "التي", "الذي", "مع", "كل", "بعد", "قبل", "هذا", "هذه", "ذلك",
}


ARABIC_PREFIXES = ("وال", "بال", "كال", "فال", "ال")
ARABIC_SUFFIXES = ("ها", "هم", "ات", "ين", "ون", "ية", "ه")


def stem(token):
    """A light stem: enough to join refund/refunds and الكتاب/كتاب."""
    if token.isascii():
        if len(token) > 3 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 3 and token.endswith("es"):
            return token[:-2]
        if len(token) > 2 and token.endswith("s") and not token.endswith("ss"):
            return token[:-1]
        return token
    for prefix in ARABIC_PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            token = token[len(prefix):]
            break
    for suffix in ARABIC_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            token = token[: -len(suffix)]
            break
    return token


def tokens(text):
    """Lowercased, normalised, stemmed, stopword-free tokens for one string."""
    text = normalize_arabic(clean(text).lower())
    return [
        stem(token)
        for token in TOKEN.findall(text)
        if token not in STOPWORDS and len(token) > 1
    ]


# Hand-written, not corpus-derived: a small bilingual alias map for the ways a
# question asks about a document. Kept short and readable on purpose.
ALIASES = {
    "found": ["discover", "unearth", "located"],
    "discovered": ["find", "found"],
    "kept": ["display", "exhibit", "housed", "museum"],
    "display": ["exhibit", "kept", "shown"],
    "built": ["construct", "erected", "founded"],
    "founded": ["built", "established", "created"],
    "created": ["founded", "built", "established"],
    "opened": ["inaugurated", "established"],
    "writer": ["author", "novelist"],
    "author": ["writer", "novelist"],
    "stone": ["stele", "slab"],
    "scripts": ["script", "writing", "inscriptions"],
    "weight": ["heavy", "tonnes"],
    "price": ["cost", "ticket"],
    "أُنشئ": ["بنى", "أنشأ", "تأسس"],
    "أنشئ": ["بنى", "أنشأ", "تأسس"],
    "الكاتب": ["المؤلف", "الأديب"],
    "المؤلف": ["الكاتب", "الأديب"],
    "عصر": ["عهد", "زمن"],
    "عهد": ["عصر", "زمن"],
    "محلات": ["متاجر", "دكاكين"],
    "متاجر": ["محلات", "دكاكين"],
    "سنة": ["عام", "تاريخ"],
    "عام": ["سنة"],
}


def expand(tokens_in):
    """Query-side expansion: add the aliases of each token, keeping the original."""
    out = list(tokens_in)
    for token in tokens_in:
        for alias in ALIASES.get(token, ()):
            stemmed = stem(normalize_arabic(alias.lower())) if not alias.isascii() else stem(alias.lower())
            if stemmed not in out:
                out.append(stemmed)
    return out


def trigrams(text, size=4):
    """Character pieces, so morphology does not have to match exactly."""
    cleaned = re.sub(r"[^0-9a-z\u0600-\u06FF]", "", normalize_arabic(clean(text).lower()))
    return [cleaned[index:index + size] for index in range(max(0, len(cleaned) - size + 1))]


def sentences(text):
    """The page as whole sentences: wrapped PDF lines are joined first."""
    joined = re.sub(r"\s*\n\s*", " ", text or "")
    return [piece.strip() for piece in re.split(r"(?<=[.!?؟])\s+", joined) if len(piece.strip()) > 12]
