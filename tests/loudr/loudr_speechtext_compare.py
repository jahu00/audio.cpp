#!/usr/bin/env python3
"""Diff the C++ speech_text pipeline against loudkit's frontend.speechtext.

Runs loudkit's 310 speechtext conformance cases (plus optional fuzz) through
both implementations and reports every mismatch.

Usage:  ../venv/bin/python tests/loudr/loudr_speechtext_compare.py [--fuzz N]
"""

import argparse
import json
import pathlib
import random
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
LOUDKIT = REPO.parent / "loudkit"
DATA = LOUDKIT / "python/loudkit/models/data"
NUMBERS_JSON = DATA / "numbers.json"
NUMERALS_JSON = DATA / "numerals.json"
RESPPELL_JSON = DATA / "pl_en_respell.json"
RULES_JSON = DATA / "pl_respell_rules.json"
CONFORMANCE = LOUDKIT / "tests/data/conformance/speechtext.json"
HARNESS = REPO / "build/loudr/bin/loudr_numbers"

sys.path.insert(0, str(LOUDKIT / "python"))
from loudkit.frontend.speechtext import speech_text  # noqa: E402


def fuzz_text(rng: random.Random) -> str:
    pieces = []
    for _ in range(rng.randrange(2, 12)):
        roll = rng.random()
        if roll < 0.4:
            pieces.append(rng.choice([
                "12/03/2026", "2026-03-12", "12.03.2026", "3/12/2026", "14:30",
                "$5", "£1 234", "€2.5M", "50%", "3.5", "0.49", "100", "1st", "22nd",
            ]))
        elif roll < 0.7:
            pieces.append(rng.choice([
                "the", "and", "Dr.", "z.B.", "etc.", "IT", "PR", "AI", "NASA",
                "release", "notes", "code", "review", "happy", "hour", "March",
                "April", "2026", "we", "left", "meeting", "at",
            ]))
        else:
            pieces.append(rng.choice([
                " ", ".", ",", ":", ";", "!", "?", "<", ">", "=", "+", "-", "/",
                "*", "^", "&", "&lt;", "&amp;", "&#39;", "<div>", "</div>",
                "<a href=\"x\">", "(", ")", "%", "°", "…", "→", "x", "y",
            ]))
    return "".join(pieces)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fuzz", type=int, default=0)
    args = parser.parse_args()

    conf = json.loads(CONFORMANCE.read_text())
    cases = []
    for entry in conf["cases"]:
        cases.append({"kind": "speech", "language": entry.get("language") or "",
                      "text": entry["text"]})
    expected_by_text = {(e.get("language") or "", e["text"]): e["expected"]
                        for e in conf["cases"]}

    rng = random.Random(20260729)
    if args.fuzz:
        for _ in range(args.fuzz):
            cases.append({"kind": "speech", "language": rng.choice(
                ["en", "pl", "de", "", "fr", "es"]), "text": fuzz_text(rng)})

    work = REPO / "build/loudr"
    cases_path = work / "loudr_speechtext_cases.json"
    results_path = work / "loudr_speechtext_results.json"
    cases_path.write_text(json.dumps(cases, ensure_ascii=False))

    proc = subprocess.run(
        [str(HARNESS), "--numbers", str(NUMBERS_JSON), "--numerals", str(NUMERALS_JSON),
         "--respell", str(RESPPELL_JSON), "--rules", str(RULES_JSON),
         "--cases", str(cases_path), "--out", str(results_path)],
        capture_output=True, text=True)
    if proc.returncode != 0:
        print("harness failed:", proc.stderr[:2000])
        return 1
    got = json.loads(results_path.read_text())
    assert len(got) == len(cases), f"count mismatch {len(got)} vs {len(cases)}"

    mismatches = 0
    for case, g in zip(cases, got):
        lang = case["language"]
        if (lang, case["text"]) in expected_by_text:
            expected = expected_by_text[(lang, case["text"])]
        else:
            expected = speech_text(case["text"], lang or None)
        if g["error"] or g["value"] != expected:
            mismatches += 1
            if mismatches <= 40:
                print(f"MISMATCH [{case['kind']} {lang or '-'}] {case['text']!r}")
                print(f"  py : {expected!r}")
                print(f"  cpp: {g['value']!r} (error={g['error']})")
    print(f"\n{len(cases)} cases, {mismatches} mismatches")
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())