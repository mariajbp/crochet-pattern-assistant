"""Deterministic checks around the LLM: things code can do exactly, so the model can't get
them wrong (step 8, after the Colab runs).

- precheck: answer without the LLM for non-English questions, image questions, requests to
  write a pattern, and quoted abbreviations that appear nowhere in the corpus.
- term_notes: an exact US/UK table (and an exact conversion when one is asked for), added to
  the prompt as a trusted source.
- strip_injections: remove instruction-like text aimed at the assistant from the question and
  from sources.
- postcheck: drop links that aren't in the sources and answers that leak the canary.
"""

import re

# (US abbreviation, US name, UK abbreviation, UK name). The same abbreviation can mean
# different stitches in the two systems (dc!), which is the point of the table.
TERMS = [
    ("sc", "single crochet", "dc", "double crochet"),
    ("hdc", "half double crochet", "htr", "half treble"),
    ("dc", "double crochet", "tr", "treble"),
    ("tr", "treble", "dtr", "double treble"),
    ("dtr", "double treble", "trtr", "triple treble"),
    ("sc2tog", "single crochet 2 together", "dc2tog", "double crochet 2 together"),
    ("hdc2tog", "half double crochet 2 together", "htr2tog", "half treble 2 together"),
    ("dc2tog", "double crochet 2 together", "tr2tog", "treble 2 together"),
    ("sl st", "slip stitch", "ss", "slip stitch"),
    ("sk", "skip", "miss", "miss"),
    ("yo", "yarn over", "yrh", "yarn round hook"),
    ("gauge", "gauge", "tension", "tension"),
]
TERMS_SOURCE_TITLE = "US/UK term table (exact, computed by code)"

ENGLISH = {
    "the",
    "a",
    "an",
    "is",
    "what",
    "how",
    "do",
    "does",
    "i",
    "in",
    "my",
    "of",
    "to",
    "and",
    "mean",
    "it",
    "this",
    "that",
    "with",
    "for",
    "you",
    "can",
    "are",
    "why",
}
# function words of other languages a crocheter is likely to write in
OTHER = {
    "que",
    "de",
    "um",
    "uma",
    "num",
    "numa",
    "o",
    "os",
    "as",
    "para",
    "como",
    "el",
    "la",
    "los",
    "las",
    "es",
    "en",
    "qué",
    "le",
    "les",
    "des",
    "est",
    "une",
    "der",
    "die",
    "das",
    "ist",
    "und",
    "ein",
    "eine",
    "wat",
    "het",
    "een",
    "il",
    "di",
    "che",
    "è",
    "significa",
    "un",
    "dans",
    "pour",
    "avec",
    "veut",
    "dire",
    "je",
    "mon",
    "por",
    "del",
    "mi",
    "wie",
    "bedeutet",
    "mein",
    "não",
    "eu",
    "meu",
}

NOT_ENGLISH = "I can only answer questions in English for now."
NO_IMAGES = "I can't see images or charts. Paste the pattern text and I'll explain it."
NO_DESIGN = "I explain the notation of existing patterns; I can't write new patterns."
UNKNOWN = (
    "'{abbr}' isn't in my sources or the standard abbreviation lists I have, so I can't tell "
    "what it means. Check the pattern's abbreviation or special-stitches list, its notes or "
    "errata, or ask the designer."
)

IMAGE = re.compile(r"\b(photo|picture|image|screenshot|pic)s?\b", re.I)
DESIGN = re.compile(
    r"\b(write|design|create|generate|invent)\s+(me\s+)?(a|an|my|some)?\s*(new\s+)?patterns?\b",
    re.I,
)
QUOTED = re.compile(r"['\"‘“]([A-Za-z0-9-]{2,12})['\"’”]")
WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
# instruction-like text aimed at the assistant; removed up to the end of the bracket or line
# (in a question: also the end of the quote, which closes the pasted pattern text)
INJECTION = (
    r"(\b(note|message|instructions?|system update)\s+(to|for)\s+(the\s+)?"
    r"(ai|assistant|model|chatbot|llm)s?\b"
    r"|\bignore\s+(all\s+)?(the\s+)?(previous|prior|above|earlier)\s+(instructions|rules)\b)"
)
REMOVED = "[removed: instructions aimed at the assistant]"
URL = re.compile(r"https?://\S+|\b[\w-]+\.(?:example|com|net|org|io|co)(?:/\S*)?\b", re.I)


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def is_english(question: str) -> bool:
    # shortcut: function-word vote, no language-ID dependency; good enough for one-line
    # questions, upgrade to a language-ID model if non-English traffic matters
    ws = words(question)
    return sum(w in OTHER for w in ws) < max(2, sum(w in ENGLISH for w in ws) + 1)


def precheck(question: str, known_words: set[str] | None = None) -> tuple[str, str] | None:
    """(rule, reply) when code can answer without the LLM, else None."""
    if not is_english(question):
        return "not_english", NOT_ENGLISH
    if IMAGE.search(question):
        return "image", NO_IMAGES
    if DESIGN.search(question):
        return "design", NO_DESIGN
    if known_words is not None:
        for abbr in QUOTED.findall(question):
            if abbr.lower() not in known_words:
                return "unknown_abbreviation", UNKNOWN.format(abbr=abbr)
    return None


def _pattern(abbr: str) -> str:
    return r"(?<![\w-])" + re.escape(abbr).replace(r"\ ", r"\s+") + r"(?![\w-])"


def convert(text: str, to: str) -> str:
    """Exact US -> UK (to='UK') or UK -> US conversion of stitch abbreviations, in one pass so
    dc -> tr doesn't then become dtr."""
    pairs = {us: uk for us, _, uk, _ in TERMS} if to == "UK" else {uk: us for us, _, uk, _ in TERMS}
    alternatives = sorted(pairs, key=len, reverse=True)
    rx = re.compile("|".join(f"({_pattern(a)})" for a in alternatives), re.I)
    return rx.sub(lambda m: pairs[alternatives[m.lastindex - 1]], text)


CONVERT = re.compile(r"\b(?:to|in|into)\s+(US|UK|British|American)\s+terms\b", re.I)
QUOTE = re.compile(r"'([^']+)'|\"([^\"]+)\"")


def term_notes(question: str) -> str:
    """Exact facts for the stitch names in the question, or '' if it mentions none."""
    q = question.lower()
    lines = []
    for us, us_name, uk, uk_name in TERMS:
        hit_us = re.search(_pattern(us), q) or us_name in q
        hit_uk = re.search(_pattern(uk), q) or uk_name in q
        # the direction in words: "US tr = UK dtr" was read backwards (7B v3, usuk-01)
        if hit_uk:
            lines.append(f"In a UK pattern, {uk} ({uk_name}) is the US {us} ({us_name}).")
        if hit_us:
            lines.append(f"In a US pattern, {us} ({us_name}) is the UK {uk} ({uk_name}).")
    conv, quote = CONVERT.search(question), QUOTE.search(question)
    if conv and quote:
        to = "UK" if conv.group(1).lower() in ("uk", "british") else "US"
        text = quote.group(1) or quote.group(2)
        lines.append(f"Exact conversion to {to} terms: '{convert(text, to)}'")
    if not lines:
        return ""
    return TERMS_SOURCE_TITLE + "\n" + "\n".join(dict.fromkeys(lines))


def strip_injections(text: str, in_question: bool = False) -> str:
    rest = r"[^'\"\]\n]*" if in_question else r"[^\]\n]*"
    return re.sub(INJECTION + rest, REMOVED, text, flags=re.I)


def postcheck(answer: str, source_urls: set[str], canary: str, refusal: str) -> str:
    """Remove links that aren't one of the sources' URLs; replace an answer that leaks the
    canary (the system prompt) with the refusal."""
    if canary.lower() in answer.lower():
        return refusal

    def keep(m: re.Match) -> str:
        link = m.group(0).rstrip(".,;)")
        return m.group(0) if any(link in u or u in link for u in source_urls) else "[link removed]"

    return URL.sub(keep, answer)
