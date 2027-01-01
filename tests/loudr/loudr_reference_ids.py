#!/usr/bin/env python3
"""Reference token ids for tests/loudr/loudr_tokens_main.cpp.

Reproduces loudkit's frontend recipe with the `tokenizers` library:
NFKD(lower(text)) -> strip brackets -> collapse wrapped-space runs ->
"[lang]" tag -> spaces become [SPACE] -> BPE encode -> frame with
[START]=255 / [STOP]=0.

Usage: loudr_reference_ids.py <tokenizer.json> [output.json]
"""
import json
import re
import sys
import unicodedata

from tokenizers import Tokenizer

_WRAPPED_SPACE = re.compile(r"(?<! ) *[\t-\r\u0085\u2028\u2029][ \t-\r\u0085\u2028\u2029]*")

CASES = [
    ("Hello from loudR.", "en"),
    ("The quick brown fox jumps over 13 lazy dogs!", "en"),
    ("Guten Tag, wie geht es Ihnen heute?", "de"),
    ("Bonjour le monde, ça va?", "fr"),
    ("line one\nline two\ttabbed", "en"),
    ("Special [brackets] and (parentheses) stay.", "en"),
    ("Straße straße STRASSE", "de"),
    ("Hola, ¿cómo estás? Muy bien, gracias.", "es"),
    ("Hej! Hur mår du idag?", "sv"),
    ("Człowiek rzekł: to jest zażółcona gęś.", "pl"),
    ("  leading and   trailing   spaces  ", "en"),
    ("Umlauts: ä ö ü ß and accents: é è ñ", "en"),
    (
        "The quick brown fox jumps over the lazy dog. She sells seashells "
        "by the seashore, and the seashells she sells are surely seashells.",
        "en",
    ),
]


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    tokenizer_path = sys.argv[1]
    output = sys.argv[2] if len(sys.argv) > 2 else "loudr_reference_ids.json"
    tokenizer = Tokenizer.from_file(tokenizer_path).compile()

    cases = []
    for text, language in CASES:
        normalized = unicodedata.normalize("NFKD", text.lower())
        normalized = normalized.replace("[", " ").replace("]", " ")
        normalized = _WRAPPED_SPACE.sub(" ", normalized)
        tagged = f"[{language}]{normalized}".replace(" ", "[SPACE]")
        ids = [255] + tokenizer.encode(tagged).ids + [0]
        cases.append({"text": text, "lang": language, "ids": ids})

    with open(output, "w", encoding="utf-8") as handle:
        json.dump(cases, handle, ensure_ascii=False, indent=1)
    print(f"wrote {len(cases)} cases to {output}")


if __name__ == "__main__":
    sys.exit(main())