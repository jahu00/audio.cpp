#!/usr/bin/env python3
"""Render a loudkit reference WAV for audio.cpp end-to-end parity checks.

Usage:
    loudr_reference_synth.py --model-dir ../models/loudr-1 --voice joe \
        --seed 7 --text "Hello there." --out /tmp/loudr_ref.wav

The matching audio.cpp invocation is:
    audiocpp_cli --task tts --family loudr --model <pkg>.gguf \
        --text "<text>" --request-option voice_id=<voice> \
        --request-option seed=<seed> --out <out.wav>
"""
import argparse

import loudkit as lk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--voice", default="joe")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    engine = lk.load(args.model_dir, device="cpu")
    result = engine.synthesize(args.text, engine.voice(args.voice), seed=args.seed)
    result.save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()