#!/usr/bin/env python3
"""Diff the C++ postprocess-detector port against loudkit's postprocess.py.

Drives every section of loudkit's shared conformance fixture
(tests/data/conformance/postprocess.json) plus the sampler eos_peak vectors
(vectors.json), through both implementations, and reports every mismatch.
Token shapes are built with the fixture's own shape builder (copied from
loudkit's test_postprocess.py), and the expected side calls the same loudkit
functions its tests call.

Usage:  ../venv/bin/python tests/loudr/loudr_postprocess_compare.py [--fuzz N]
"""

import argparse
import json
import pathlib
import random
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
LOUDKIT = REPO.parent / "loudkit"
FIXTURE = LOUDKIT / "tests/data/conformance/postprocess.json"
VECTORS = LOUDKIT / "tests/data/conformance/vectors.json"
HARNESS = REPO / "build/loudr/bin/loudr_postprocess"

sys.path.insert(0, str(LOUDKIT / "python"))
from loudkit.postprocess import (  # noqa: E402
    PostprocessConfig,
    ceiling_for,
    desperation_cut,
    ended_tail_trim,
    inspect,
    is_stalled,
    is_trailing_filler,
    repetition_cut,
    terminal_echo_cut,
)
from loudkit.rng import uniforms  # noqa: E402
from loudkit.sampler import LRSamplerV1  # noqa: E402
from loudkit.config import SamplingConfig  # noqa: E402


def build(shape):
    """The fixture's token-shape builder (loudkit test_postprocess.py)."""
    out = []
    for segment in shape:
        kind, count = segment[0], segment[1]
        if kind == "speech":
            out.extend(20 + i % 60 for i in range(count))
        elif kind == "quiet":
            out.extend(i % 8 for i in range(count))
        elif kind == "sil":
            out.extend(i % 4 for i in range(count))
        elif kind == "breath":
            out.extend(4 + i % 4 for i in range(count))
        elif kind == "cycle":
            cycle = [20 + i % 60 for i in range(count)]
            out.extend(cycle * segment[2])
        elif kind == "cycle_mixed":
            half = count // 2
            cycle = [20 + i for i in range(count - half)] + [i % 8 for i in range(half)]
            out.extend(cycle * segment[2])
        elif kind == "dead":
            out.extend([12] * count)
        elif kind == "sigh":
            out.extend([13] * count)
        elif kind == "cycle_dead":
            half = count // 2
            cycle = [20 + i for i in range(count - half)] + [12] * half
            out.extend(cycle * segment[2])
        else:
            raise ValueError(f"unknown segment kind {kind!r}")
    return out


def config_from(fx, **overrides):
    return PostprocessConfig(**{**fx["config"], **overrides})


def config_payload(fx, **overrides):
    """The override block for the C++ harness (defaults live in the binary)."""
    payload = {}
    base = fx["config"]
    merged = {**base, **overrides}
    for key, value in merged.items():
        if key == "mode":
            payload[key] = value
        elif isinstance(value, tuple):
            payload[key] = list(value)
        else:
            payload[key] = value
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fuzz", type=int, default=200,
                        help="random shape-soup inspect cases to add")
    args = parser.parse_args()

    fx = json.loads(FIXTURE.read_text())
    sil = fx["silence_token_ids"]
    cases = []
    expects = []

    def add(case, expect):
        cases.append(case)
        expects.append(expect)

    # -- ceiling + language guard -----------------------------------------
    for case in fx["ceiling"] + fx["language_guard"]["cases"]:
        add({"kind": "ceiling", "text_tokens": case["text_tokens"],
             "window": case["window"], "config": config_payload(fx)},
            case["expect"])

    # -- trailing filler ----------------------------------------------------
    for case in fx["trailing_filler"]:
        tokens = build(case["shape"])
        add({"kind": "filler", "tokens": tokens, "index": case["from"],
             "silence": sil, "config": config_payload(fx)},
            case["expect"])

    # -- repetition ----------------------------------------------------------
    for case in fx["repetition"]:
        tokens = build(case["shape"])
        got = repetition_cut(tokens, silence=sil, config=config_from(fx))
        add({"kind": "loop", "tokens": tokens, "silence": sil,
             "config": config_payload(fx)},
            None if got is None else [got, _loop_resumed(tokens, sil, config_from(fx))])

    # -- stall (with and without the render censuses) ------------------------
    stall_section = fx["stall"]
    for case in stall_section["cases"]:
        tokens = build(case["shape"])
        if case["render_ids"]:
            overrides = {"silence_render_ids": tuple(stall_section["silence_render_ids"]),
                         "quiet_render_ids": tuple(stall_section["quiet_render_ids"])}
        else:
            overrides = {}
        cfg = config_from(fx, **overrides)
        payload = config_payload(fx, **overrides)
        add({"kind": "stall", "tokens": tokens, "hit_ceiling": case["hit_ceiling"],
             "silence": sil, "config": payload},
            case["stalled"])
        want = case["expect"]
        add({"kind": "inspect", "tokens": tokens, "text_tokens": case["text_tokens"],
             "min_tokens": case["min_tokens"], "eos_peak_at": case["eos_peak_at"],
             "eos_peak_prob": case["eos_peak_prob"], "ended": case["ended"],
             "is_terminal": case["is_terminal"], "hit_ceiling": case["hit_ceiling"],
             "silence": sil, "config": payload},
            {"keep": want["keep"], "reason": want["reason"], "suspect": want["suspect"]})

    # -- starved rescue -------------------------------------------------------
    for case in fx["starved_rescue"]["cases"]:
        tokens = build(case["shape"])
        payload = config_payload(fx)
        got = inspect(tokens,
                      text_token_count=case["text_tokens"],
                      min_tokens=case["min_tokens"],
                      eos_peak_at=case["eos_peak_at"],
                      eos_peak_prob=case["eos_peak_prob"],
                      ended=case["ended"],
                      is_terminal=case["is_terminal"],
                      hit_ceiling=case["hit_ceiling"],
                      silence=sil,
                      config=config_from(fx))
        add({"kind": "inspect", "tokens": tokens, "text_tokens": case["text_tokens"],
             "min_tokens": case["min_tokens"], "eos_peak_at": case["eos_peak_at"],
             "eos_peak_prob": case["eos_peak_prob"], "ended": case["ended"],
             "is_terminal": case["is_terminal"], "hit_ceiling": case["hit_ceiling"],
             "silence": sil, "config": payload},
            {"keep": got.keep, "reason": got.reason, "suspect": got.suspect})

    # -- repetition_silence / repetition_resume --------------------------------
    # The census override lives on the section (repetition_silence ships both
    # render censuses); each case pins both the loop cut ("loop") and the full
    # verdict ("expect").
    for section_name in ("repetition_silence", "repetition_resume"):
        section = fx[section_name]
        overrides = {}
        if "silence_render_ids" in section:
            overrides["silence_render_ids"] = tuple(section["silence_render_ids"])
            overrides["quiet_render_ids"] = tuple(section["quiet_render_ids"])
        payload = config_payload(fx, **overrides)
        cfg = config_from(fx, **overrides)
        for case in section["cases"]:
            tokens = build(case["shape"])
            loop = repetition_cut(tokens, silence=sil, config=cfg)
            add({"kind": "loop", "tokens": tokens, "silence": sil, "config": payload},
                None if loop is None else [loop, case["loop"] is not None and
                                           _loop_resumed(tokens, sil, cfg)])
            want = case["expect"]
            add({"kind": "inspect", "tokens": tokens, "text_tokens": case["text_tokens"],
                 "min_tokens": case["min_tokens"], "eos_peak_at": case["eos_peak_at"],
                 "eos_peak_prob": case["eos_peak_prob"], "ended": case["ended"],
                 "is_terminal": case["is_terminal"], "hit_ceiling": case["hit_ceiling"],
                 "silence": sil, "config": payload},
                {"keep": want["keep"], "reason": want["reason"], "suspect": want["suspect"]})

    # -- desperation / ended_tail / terminal_echo / dropout ---------------------
    for case in fx["desperation"]:
        tokens = build(case["shape"])
        got = desperation_cut(tokens,
                              text_token_count=case["text_tokens"],
                              min_tokens=case["min_tokens"],
                              eos_peak_at=case["eos_peak_at"],
                              silence=sil,
                              config=config_from(fx),
                              peak_allowed=case.get("peak_allowed", True))
        add({"kind": "desperation", "tokens": tokens,
             "text_tokens": case["text_tokens"], "min_tokens": case["min_tokens"],
             "eos_peak_at": case["eos_peak_at"], "silence": sil,
             "peak_allowed": case.get("peak_allowed", True),
             "config": config_payload(fx)},
            -1 if got is None else got)

    for case in fx["ended_tail"]:
        tokens = build(case["shape"])
        got = ended_tail_trim(tokens, silence=sil, config=config_from(fx),
                              is_terminal=case.get("is_terminal", False))
        add({"kind": "ended_tail", "tokens": tokens, "silence": sil,
             "is_terminal": case.get("is_terminal", False),
             "config": config_payload(fx)},
            -1 if got is None else got)

    for case in fx["terminal_echo"]:
        got = terminal_echo_cut(token_count=case["token_count"],
                                eos_peak_at=case["eos_peak_at"],
                                eos_peak_prob=case["eos_peak_prob"],
                                min_tokens=case["min_tokens"],
                                is_terminal=case["is_terminal"],
                                hit_ceiling=case["hit_ceiling"],
                                config=config_from(fx))
        add({"kind": "echo", "token_count": case["token_count"],
             "eos_peak_at": case["eos_peak_at"], "eos_peak_prob": case["eos_peak_prob"],
             "min_tokens": case["min_tokens"], "is_terminal": case["is_terminal"],
             "hit_ceiling": case["hit_ceiling"], "config": config_payload(fx)},
            -1 if got is None else got)

    for case in fx["dropout"]["cases"]:
        tokens = list(range(20, 20 + case["tokens"]))
        got = inspect(tokens,
                      text_token_count=case["text_tokens"],
                      min_tokens=10,
                      eos_peak_at=-1,
                      eos_peak_prob=0.0,
                      ended=True,
                      is_terminal=True,
                      hit_ceiling=False,
                      silence=sil,
                      config=config_from(fx))
        add({"kind": "inspect", "tokens": tokens, "text_tokens": case["text_tokens"],
             "min_tokens": 10, "eos_peak_at": -1, "eos_peak_prob": 0.0,
             "ended": True, "is_terminal": True, "hit_ceiling": False,
             "silence": sil, "config": config_payload(fx)},
            {"keep": got.keep, "reason": got.reason, "suspect": got.suspect})

    # -- resolve (the precedence table: full inspect verdicts) ------------------
    for case in fx["resolve"]:
        tokens = build(case["shape"])
        overrides = {"mode": case["mode"]} if "mode" in case else {}
        payload = config_payload(fx, **overrides)
        want = case["expect"]
        got = inspect(tokens,
                      text_token_count=case["text_tokens"],
                      min_tokens=case["min_tokens"],
                      eos_peak_at=case["eos_peak_at"],
                      eos_peak_prob=case["eos_peak_prob"],
                      ended=case["ended"],
                      is_terminal=case["is_terminal"],
                      hit_ceiling=case["hit_ceiling"],
                      silence=sil,
                      config=config_from(fx, **overrides))
        add({"kind": "inspect", "tokens": tokens, "text_tokens": case["text_tokens"],
             "min_tokens": case["min_tokens"], "eos_peak_at": case["eos_peak_at"],
             "eos_peak_prob": case["eos_peak_prob"], "ended": case["ended"],
             "is_terminal": case["is_terminal"], "hit_ceiling": case["hit_ceiling"],
             "silence": sil, "config": payload},
            {"keep": want["keep"], "reason": want["reason"], "suspect": want["suspect"]})

    # -- the sampler's eos_peak (vectors.json) ------------------------------------
    for case in json.loads(VECTORS.read_text())["eos_peak"]["cases"]:
        r = case["logits_recipe"]
        cfg = SamplingConfig(temperature=case["config"]["temperature"],
                             repetition_penalty=case["config"]["repetition_penalty"],
                             min_p=case["config"]["min_p"],
                             silence_token_ids=tuple(case["config"]["silence_token_ids"]))
        sampler = LRSamplerV1(cfg, seed=case["seed"],
                              stop_token=case["stop_token"], eos_floor=case["eos_floor"])
        seen = [False] * r["vocab"]
        for step in range(r["steps"]):
            u = uniforms(r["seed"], r["stream"], step, 1, r["vocab"])[0]
            row = (u * r["scale"] + r["offset"]).astype("float32")
            seen[sampler(row, step=step, seen=seen)] = True
        at, prob = sampler.eos_peak
        add({"kind": "eos_peak", "seed": case["seed"], "stop_token": case["stop_token"],
             "eos_floor": case["eos_floor"], "steps": r["steps"],
             "config": case["config"],
             "logits": {"seed": r["seed"], "stream": r["stream"], "scale": r["scale"],
                        "offset": r["offset"], "vocab": r["vocab"]}},
            {"at": at, "prob": prob})

    # -- fuzz: random shape soup through inspect ------------------------------------
    if args.fuzz > 0:
        rng = random.Random(20260729)
        kinds = ["speech", "quiet", "sil", "breath", "cycle", "cycle_mixed"]
        for _ in range(args.fuzz):
            shape = []
            for _ in range(rng.randrange(1, 6)):
                kind = rng.choice(kinds)
                if kind in ("cycle", "cycle_mixed"):
                    shape.append([kind, rng.randrange(1, 14), rng.randrange(1, 6)])
                else:
                    shape.append([kind, rng.randrange(0, 90)])
            tokens = build(shape)
            if not tokens:
                continue
            text_tokens = rng.randrange(0, 60)
            case = {"kind": "inspect", "tokens": tokens, "text_tokens": text_tokens,
                    "min_tokens": rng.choice([0, 10, 24, 48]),
                    "eos_peak_at": rng.choice([-1] + list(range(0, len(tokens) + 5))),
                    "eos_peak_prob": rng.choice([0.0, 0.001, 0.02, 0.05, 0.11, 0.5]),
                    "ended": rng.random() < 0.6,
                    "is_terminal": rng.random() < 0.5,
                    "hit_ceiling": rng.random() < 0.3,
                    "silence": sil, "config": config_payload(fx)}
            got = inspect(tokens,
                          text_token_count=case["text_tokens"],
                          min_tokens=case["min_tokens"],
                          eos_peak_at=case["eos_peak_at"],
                          eos_peak_prob=case["eos_peak_prob"],
                          ended=case["ended"],
                          is_terminal=case["is_terminal"],
                          hit_ceiling=case["hit_ceiling"],
                          silence=sil,
                          config=config_from(fx))
            add(case, {"keep": got.keep, "reason": got.reason, "suspect": got.suspect})

    # -- run both sides --------------------------------------------------------------
    work = pathlib.Path("/tmp/loudr_postprocess_compare")
    work.mkdir(exist_ok=True)
    cases_path = work / "cases.json"
    got_path = work / "got.json"
    cases_path.write_text(json.dumps(cases))
    subprocess.run([str(HARNESS), "--cases", str(cases_path), "--out", str(got_path)],
                   check=True)
    got = json.loads(got_path.read_text())

    rtol = json.loads(VECTORS.read_text())["eos_peak"]["prob_rtol"]
    mismatches = 0
    for i, (case, want, have) in enumerate(zip(cases, expects, got)):
        if case["kind"] == "eos_peak":
            ok = (have["at"] == want["at"] and
                  abs(have["prob"] - want["prob"]) <= rtol * abs(want["prob"]))
        else:
            ok = have == want
        if not ok:
            mismatches += 1
            print(f"MISMATCH case {i} ({case['kind']}):")
            print(f"  want: {want}")
            print(f"  got:  {have}")
            if mismatches > 10:
                print("... stopping after 10 mismatches")
                break
    print(f"{len(cases)} cases, {mismatches} mismatches")
    return 1 if mismatches else 0


def _loop_resumed(tokens, silence, cfg):
    """The loudkit loop candidate's `resumed` flag (internal helper)."""
    from loudkit.postprocess import _loop_candidate

    found = _loop_candidate(tokens, silence=silence, config=cfg)
    return False if found is None else found[1]


if __name__ == "__main__":
    sys.exit(main())