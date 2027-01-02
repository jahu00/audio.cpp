#!/usr/bin/env python3
"""Diff the C++ number-grammar port against loudkit's frontend.numbers.

Generates cases (the conformance cardinals/gendered, random integers across
the whole range, and prose snippets exercising expand/roman/times/abbrev),
runs them through both implementations, and reports every mismatch.

Usage:  ../venv/bin/python tests/loudr/loudr_numbers_compare.py [--limit N]
"""

import argparse
import json
import pathlib
import random
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
LOUDKIT = REPO.parent / "loudkit"
NUMBERS_JSON = LOUDKIT / "python/loudkit/models/data/numbers.json"
CONFORMANCE = LOUDKIT / "tests/data/conformance/numbers.json"
HARNESS = REPO / "build/loudr/bin/loudr_numbers"

sys.path.insert(0, str(LOUDKIT / "python"))
from loudkit.frontend import dates as D  # noqa: E402
from loudkit.frontend import letters as L  # noqa: E402
from loudkit.frontend import numbers as N  # noqa: E402

LANGUAGES = sorted(json.loads(NUMBERS_JSON.read_text())["languages"].keys())


def build_cases(rng: random.Random):
    cases = []
    conf = json.loads(CONFORMANCE.read_text())

    # The shipped conformance cardinals and gendered forms.
    for language, entries in conf.get("cardinals", {}).items():
        for entry in entries:
            cases.append({"kind": "cardinal", "language": language,
                          "value": entry["value"]})
    for entry in conf.get("gendered", []):
        cases.append({"kind": "cardinal", "language": entry["language"],
                      "value": entry["value"], "gender": entry["gender"]})

    # Random integers across the full range for every language, plus the
    # boundary values around each scale.
    for language in LANGUAGES:
        grammar = N._grammars()[language]
        ceiling = grammar.scales[0].value * 1000
        values = {0, 1, 9, 10, 11, 16, 19, 20, 21, 99, 100, 101, 110, 999, 1000,
                  1001, 100000, 999999, 1000000, 1000001, 999999999,
                  1000000000, 1000000000000, ceiling - 1, ceiling // 2,
                  ceiling // 2 + 1, ceiling - 2}
        for _ in range(40):
            values.add(rng.randrange(0, ceiling))
        for _ in range(10):
            values.add(rng.randrange(0, 100))
        for value in sorted(values):
            cases.append({"kind": "cardinal", "language": language, "value": value})

    # Prose: every fixture sentence, plus generated sentences with numbers,
    # roman numerals, times, abbreviations, phone runs, and unicode digits.
    texts = []
    for language, entries in conf.get("cardinals", {}).items():
        for entry in entries:
            texts.append((language, str(entry["value"])))
    snippets = {
        "en": [
            "I have 2 apples and 345 oranges.",
            "The price is 1.234,56 EUR.",
            "Call +1 555 123 4567 now.",
            "Chapter IV and World War II.",
            "Meet me at 14:30 and 3:45pm.",
            "z.B. etc. Dr. Smith lives on Oak Street 12.",
            "The buffer was 123.45x and 1 000 2.",
            "-45 degrees and x-45 too.",
            "Version 1.2.3 and 10:30:45 and 12 345.",
            "a123b and 123é and é123.",
            "123.45元 and 123.45x.",
            "Dr. North and Dr. 12 Main Street.",
            "Mr. and Mrs. Smith, Ms. Davis, Prof. Green.",
            "etc. The end. etc. next",
            "I went to Washington. He left.",
            "1000000 dollars and 2000000 more.",
        ],
        "de": [
            "Ich habe 2 Äpfel und 345 Orangen.",
            "Treffen wir uns um 14:30 Uhr.",
            "Die Miete ist 1.234,56 Euro.",
            "z.B. etc. Dr. Meier wohnt hier.",
            "Kapitel IV und II.",
        ],
        "pl": [
            "Mam 2 jabłka i 345 pomarańczy.",
            "Spotkajmy się o 14:30.",
            "Cena to 1 234,56 zł.",
            "np. itd. Dr Kowalski.",
        ],
        "fr": ["J'ai 2 pommes et 345 oranges.", "Le prix est de 1 234,56 euros.",
               "RDV à 14 h 30.", "etc. Dr. Martin."],
        "es": ["Tengo 2 manzanas.", "El precio es 1.234,56.", "cita a las 14:30."],
        "pt": ["Eu tenho 2 maçãs.", "O preço é 1.234,56.", "às 14:30."],
        "it": ["Ho 2 mele.", "Il prezzo è 1.234,56.", "alle 14:30."],
        "nl": ["Ik heb 2 appels.", "De prijs is 1.234,56.", "om 14:30."],
        "da": ["Jeg har 2 æbler.", "Prisen er 1.234,56.", "kl. 14:30."],
        "sv": ["Jag har 2 äpplen.", "Priset är 1.234,56.", "kl. 14:30."],
        "no": ["Jeg har 2 epler.", "Prisen er 1.234,56.", "kl. 14:30."],
        "fi": ["Minulla on 2 omenaa.", "Hinta on 1.234,56.", "klo 14:30."],
    }
    for language, chunk in snippets.items():
        texts.extend((language, s) for s in chunk)

    for language, text in texts:
        cases.append({"kind": "expand", "language": language, "text": text})
        cases.append({"kind": "roman", "language": language, "text": text})
        cases.append({"kind": "times", "language": language, "text": text})
        cases.append({"kind": "abbrev", "language": language, "text": text})

    # Foreign digits, separators, unit words, scale suffixes.
    cases.append({"kind": "fold", "language": "ar-missing", "text": "١٢٣٤٥"})
    for language in ["en", "de", "pl", "fr"]:
        cases.append({"kind": "fold", "language": language, "text": "١٢٣٤٥ ٦٧٨٩٠ ٪ ٬ ٫"})
        cases.append({"kind": "sep", "language": language})
        cases.append({"kind": "unit", "language": language, "symbol": "$"})
        cases.append({"kind": "unit", "language": language, "symbol": "€"})
        cases.append({"kind": "scale", "language": language, "suffix": "k", "count": 1})
        cases.append({"kind": "scale", "language": language, "suffix": "K", "count": 5})
        cases.append({"kind": "scale", "language": language, "suffix": "m", "count": 2})

    # Dates: numeric forms in every supported language, textual forms, years,
    # ordinals, and acronym spelling.
    date_texts = {
        "en": ["See you on 12/03/2026.", "The year is 2026.", "On 3 April 2026 we left.",
               "March 12, 2026 was a Friday.", "the 3rd of May", "I came 1st and 22nd.",
               "ISO 2026-03-12 and 2026-03-12T09:30.", "31/02/2026 is not a date.",
               "3/12/2026 stays.", "13/12/2026 reads.", "the 3 April minutes",
               "Dr. Smith arrived on 12.03.2026."],
        "de": ["Am 12.03.2026.", "Den 1. Mai 2026.", "Vom 3. bis 5. Juni.",
               "Das Jahr 2026.", "12.03.2026."],
        "pl": ["12 marca 2026.", "W dniu 12.03.2026.", "Roku 2026.", "2000 and 2001.",
               "1999 and 1066."],
        "es": ["El 12 de marzo de 2026.", "12/03/2026.", "El año 2026."],
        "fr": ["Le 12 mars 2026.", "12/03/2026.", "L'année 2026."],
        "sv": ["Den 12 mars 2026.", "12.03.2026.", "År 2026."],
        "fi": ["12. maaliskuuta 2026.", "Vuonna 2026."],
        "da": ["Den 12. marts 2026.", "År 2026."],
        "no": ["Den 12. mars 2026.", "År 2026."],
        "nl": ["Op 12 maart 2026.", "12-03-2026.", "Jaar 2026."],
        "it": ["Il 12 marzo 2026.", "12/03/2026.", "L'anno 2026."],
        "pt": ["A 12 de março de 2026.", "12/03/2026.", "O ano 2026."],
    }
    for language, chunk in date_texts.items():
        for text in chunk:
            cases.append({"kind": "dates", "language": language, "text": text})
    for language in LANGUAGES:
        for year in [1000, 1066, 1100, 1999, 2000, 2001, 2009, 2010, 2026, 2099, 2100, 2999]:
            cases.append({"kind": "say_year", "language": language, "value": year})
        for month in range(1, 13):
            cases.append({"kind": "month", "language": language, "value": month})
        for day in [1, 2, 3, 12, 31]:
            cases.append({"kind": "ordinal_day", "language": language, "value": day})
            cases.append({"kind": "ordinal_day", "language": language, "value": day,
                          "oblique": True})
    for value in [0, 1, 2, 3, 4, 5, 12, 13, 20, 21, 22, 31, 40, 52, 100, 101, 123, 999]:
        cases.append({"kind": "ordinal", "language": "en", "value": value})
        cases.append({"kind": "ordinals", "language": "en", "text": f"{value}th and {value}st"})
    # Acronyms.
    acronym_texts = [
        "IT and PR and AI.", "NASA launched it.", "The radar and the SIM.",
        "EUROPOL and NATO.", "ABCdef is not one.", "A is one letter.",
        "IT, PR i AI.", "SIGGRAPH is too long.", "x ray.", "The CEO said IT.",
        "AJ-TI test.", "dj and ceo.",
    ]
    for language in ["en", "pl", "de", "fi"]:
        for text in acronym_texts:
            cases.append({"kind": "spell", "language": language, "text": text})
    for language in ["en", "pl", "de"]:
        for word in ["IT", "PR", "AI", "CEO", "NASA", "nato", "aids", "X", "AB", "SIGGRAPH",
                     "AJ", "DJ", "Q"]:
            cases.append({"kind": "spell_one", "language": language, "text": word})
    return cases


def expected(case):
    kind = case["kind"]
    language = case.get("language", "")
    try:
        if kind == "cardinal":
            return {"value": N.cardinal(case["value"], language,
                                        gender=case.get("gender"))}
        if kind == "expand":
            return {"value": N.expand(case["text"], language)}
        if kind == "roman":
            return {"value": N.expand_roman_numerals(case["text"], language)}
        if kind == "times":
            return {"value": N.expand_times(case["text"], language)}
        if kind == "abbrev":
            return {"value": N.expand_abbreviations(case["text"], language)}
        if kind == "fold":
            return {"value": N.fold_foreign_digits(case["text"], language)}
        if kind == "sep":
            return {"value": N.decimal_separator(language)}
        if kind == "unit":
            value = N.unit_word(case["symbol"], language)
            return {"value": value if value is not None else "<null>"}
        if kind == "scale":
            value = N.scale_suffix_word(case["suffix"], case["count"], language)
            return {"value": value if value is not None else "<null>"}
        if kind == "dates":
            return {"value": D.expand_dates(case["text"], language)}
        if kind == "ordinals":
            return {"value": D.expand_ordinals(case["text"], language)}
        if kind == "ordinal":
            value = D.ordinal(case["value"], language)
            return {"value": value if value is not None else "<null>"}
        if kind == "say_year":
            return {"value": D.say_year(case["value"], language)}
        if kind == "month":
            return {"value": D.month_name(case["value"], language)}
        if kind == "ordinal_day":
            return {"value": D.ordinal_day(case["value"], language,
                                           oblique=case.get("oblique", False))}
        if kind == "spell":
            return {"value": L.spell_acronyms(case["text"], language)}
        if kind == "spell_one":
            value = L.spell_acronym(case["text"], language)
            return {"value": value if value is not None else "<null>"}
    except Exception as exc:  # noqa: BLE001
        return {"error": True, "value": type(exc).__name__ + ": " + str(exc)}
    return {"error": True, "value": "unknown kind"}


def fuzz_text(rng: random.Random, language: str) -> str:
    """Random token soup: numbers, roman numerals, times, abbreviations,
    punctuation, unicode digits, and word fragments glued together."""
    pieces = []
    n = rng.randrange(2, 14)
    digit_runs = ["0", "7", "07", "42", "100", "1000", "1234567", "1 000", "12 345",
                  "1 000 2", "1.5", ",5", "1.234,56", "1,234.56", "1.2.3", "10:30",
                  "14:30:45", "24:00", "24:30", "3:45", "0:00", "99:99", "12:60",
                  "2:5", "-45", "+1 555 123 4567", "+12345", "٣٤", "١٢,٥",
                  "123.45x", "1 000x", "a123", "123é", "IV", "IX", "XIV", "xiv",
                  "XXXX", "z.B.", "etc.", "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.",
                  "e.g.", "14.30", "14.30.45", "Uhr", "pm", "am",
                  "12/03/2026", "2026-03-12", "12.03.2026", "3/12/2026", "13/12/2026",
                  "2026-03-12T09:30", "31/02/2026", "3 April", "March 12", "2026",
                  "1st", "22nd", "3rd", "IT", "PR", "AI", "NASA", "CEO", "nato"]
    words = ["the", "and", "Street", "North", "smith", "Smith", "OK", "x", "y",
             "Degree", "Euro", "zł", "chapter", "World War", "version", "call"]
    puncts = [" ", ".", ",", ":", ";", "!", "?", "\u00a0", "\u202f", "\t", "-",
              "\u2010", "\u2212", "\u201c", "\u201d", "'", "(", ")", "[", "]"]
    for _ in range(n):
        roll = rng.random()
        if roll < 0.55:
            pieces.append(rng.choice(digit_runs))
        elif roll < 0.8:
            pieces.append(rng.choice(words))
        else:
            pieces.append(rng.choice(puncts))
    return "".join(pieces)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--fuzz", type=int, default=0,
                        help="number of random token-soup cases per language")
    args = parser.parse_args()

    rng = random.Random(20260729)
    cases = build_cases(rng)
    if args.fuzz:
        for language in LANGUAGES:
            for _ in range(args.fuzz):
                text = fuzz_text(rng, language)
                for kind in ("expand", "roman", "times", "abbrev", "dates", "spell"):
                    cases.append({"kind": kind, "language": language, "text": text})
    if args.limit:
        cases = cases[: args.limit]

    work = REPO / "build/loudr"
    cases_path = work / "loudr_numbers_cases.json"
    results_path = work / "loudr_numbers_results.json"
    cases_path.write_text(json.dumps(cases, ensure_ascii=False))

    proc = subprocess.run(
        [str(HARNESS), "--numbers", str(NUMBERS_JSON), "--cases", str(cases_path),
         "--out", str(results_path)],
        capture_output=True, text=True)
    if proc.returncode != 0:
        print("harness failed:", proc.stderr)
        return 1
    got = json.loads(results_path.read_text())
    assert len(got) == len(cases), f"case count mismatch {len(got)} vs {len(cases)}"

    mismatches = 0
    for case, g, in zip(cases, got):
        e = expected(case)
        if e.get("error", False) or g["error"]:
            same = e.get("error", False) == g["error"]
        else:
            same = e.get("value") == g["value"]
        if not same:
            mismatches += 1
            if mismatches <= 40:
                print(f"MISMATCH [{case['kind']} {case.get('language')}] "
                      f"{case.get('text', case.get('value', ''))!r}")
                print(f"  py : {e.get('value')!r} (error={e.get('error', False)})")
                print(f"  cpp: {g['value']!r} (error={g['error']})")
    print(f"\n{len(cases)} cases, {mismatches} mismatches")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())