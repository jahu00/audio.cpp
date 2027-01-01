#!/usr/bin/env python3
"""Compare audio.cpp T3 probe logits against the loudkit ONNX reference.

Usage: compare_t3_logits.py <reference.json> <audio_cpp.json>

Reports per case: prefill argmax agreement, top-10 overlap, logit correlation
and max deviation, then the same for each greedy decode step (including whether
audio.cpp's own argmax chain would have followed the reference's).
"""
import json
import sys

import numpy as np


def report(name, ref, got):
    ref = np.asarray(ref, dtype=np.float64)
    got = np.asarray(got, dtype=np.float64)
    if ref.shape != got.shape:
        print(f"  {name}: SHAPE MISMATCH ref {ref.shape} vs got {got.shape}")
        return False
    ref_argmax = int(np.argmax(ref))
    got_argmax = int(np.argmax(got))
    top_ref = set(np.argsort(ref)[-10:].tolist())
    top_got = set(np.argsort(got)[-10:].tolist())
    corr = float(np.corrcoef(ref, got)[0, 1])
    max_dev = float(np.abs(ref - got).max())
    ok = ref_argmax == got_argmax and corr > 0.999 and max_dev < 0.05
    print(f"  {name}: argmax ref={ref_argmax} got={got_argmax} "
          f"top10_overlap={len(top_ref & top_got)}/10 corr={corr:.6f} max_dev={max_dev:.4f} "
          f"{'OK' if ok else 'DIFF'}")
    return ok


def report_embeddings(ref_case, got_case):
    ref = np.asarray(ref_case["embeddings"], dtype=np.float64).reshape(-1, 1024)
    got = np.asarray(got_case["embeddings"], dtype=np.float64).reshape(-1, 1024)
    if ref.shape != got.shape:
        print(f"  embeddings: SHAPE MISMATCH ref {ref.shape} vs got {got.shape}")
        return False
    cond_ref = np.asarray(ref_case["cond_row"], dtype=np.float64).reshape(-1, 1024)
    n_cond = cond_ref.shape[0]
    ok = True
    for label, rows in (("cond", slice(0, n_cond)),
                        ("text", slice(n_cond, ref.shape[0] - 1)),
                        ("bos", slice(ref.shape[0] - 1, ref.shape[0]))):
        a, b = ref[rows], got[rows]
        dev = float(np.abs(a - b).max())
        corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if a.size > 1 else 1.0
        good = dev < 1e-3 and corr > 0.99999
        ok &= good
        print(f"  embeddings[{label}]: max_dev={dev:.6f} corr={corr:.8f} {'OK' if good else 'DIFF'}")
    return ok


def report_layer_keys(ref_case, got_case):
    ref = ref_case.get("layer_keys")
    got = got_case.get("layer_keys")
    if ref is None or got is None:
        return True
    first_bad = None
    for layer, (a, b) in enumerate(zip(ref, got)):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        dev = float(np.abs(a - b).max())
        corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
        status = "OK" if dev < 1e-3 and corr > 0.9999 else "DIFF"
        if status == "DIFF" and first_bad is None:
            first_bad = layer
        if layer < 3 or status == "DIFF":
            print(f"  layer_keys[{layer}]: max_dev={dev:.6f} corr={corr:.8f} {status}")
    if first_bad is not None:
        print(f"  first diverging layer: {first_bad}")
    return first_bad is None


def report_layer_hiddens(ref_case, got_case):
    ref = ref_case.get("layer_hiddens")
    got = got_case.get("layer_hiddens")
    if ref is None or got is None:
        return True
    first_bad = None
    for layer, (a, b) in enumerate(zip(ref, got)):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        dev = float(np.abs(a - b).max())
        corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
        status = "OK" if dev < 5e-3 and corr > 0.9999 else "DIFF"
        if status == "DIFF" and first_bad is None:
            first_bad = layer
        if layer < 3 or status == "DIFF":
            print(f"  layer_hiddens[{layer}]: max_dev={dev:.6f} corr={corr:.8f} {status}")
    if first_bad is not None:
        print(f"  first diverging layer hidden: {first_bad}")
    return first_bad is None


def main():
    with open(sys.argv[1]) as handle:
        ref = json.load(handle)["cases"]
    with open(sys.argv[2]) as handle:
        got = json.load(handle)["cases"]

    all_ok = True
    for ref_case, got_case in zip(ref, got):
        print(ref_case["name"])
        if "embeddings" in ref_case and "embeddings" in got_case:
            all_ok &= report_embeddings(ref_case, got_case)
        if "layer_keys" in ref_case:
            all_ok &= report_layer_keys(ref_case, got_case)
        if "layer_hiddens" in ref_case:
            all_ok &= report_layer_hiddens(ref_case, got_case)
        all_ok &= report("prefill", ref_case["prefill_logits"], got_case["prefill_logits"])
        for step, (ref_step, got_step) in enumerate(
                zip(ref_case["step_logits"], got_case["step_logits"])):
            all_ok &= report(f"step{step}", ref_step, got_step)
        # Would audio.cpp's own argmaxes have followed the reference chain?
        # (The chain starts with the prefill argmax, then each decode step.)
        chain = [int(np.argmax(got_case["prefill_logits"]))]
        chain += [int(np.argmax(logits)) for logits in got_case["step_logits"]]
        followed = chain[: len(ref_case["greedy_tokens"])] == ref_case["greedy_tokens"]
        print(f"  greedy chain followed: {followed} (ref {ref_case['greedy_tokens'][:8]}...)")
        all_ok &= followed
    print("ALL OK" if all_ok else "DIVERGENCE FOUND")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())