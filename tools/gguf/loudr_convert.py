#!/usr/bin/env python3
"""Convert a loudreader/loudr-1 (or loudr-1-turbo) Hugging Face checkpoint into one
audio.cpp-native, self-contained GGUF.

Upstream (https://huggingface.co/loudreader/loudr-1, Apache-2.0) ships a packed
safetensors checkpoint whose tensor namespaces are the same diffusers-style names the
reference engine (loudreader/loudkit) uses: `t3.*` for the Llama-style token generator and
`s3gen.*` (`flow.*` conditional-flow decoder + `mel2wav.*` HiFT/NSF vocoder) for the
synthesis decoder. Those names already match what this codebase's shared S3Gen runtime
(`src/framework/codecs/s3gen_runtime.cpp`) and HiFT vocoder bind, so no name translation
is needed -- this script only stages the inputs for this project's own `audiocpp_gguf`
converter, exactly like tools/gguf/chatterbox_turbo_repack.py does.

Staged namespaces:

- `t3`      -- `t3.*` tensors with the prefix stripped. `t3.tfmr.embed_tokens.weight`
  (an 8-row placeholder embedding the reference engine never reads) is dropped.
- `s3gen`   -- `s3gen.*` tensors with the prefix stripped (`flow.*`, `mel2wav.*`).
- `voices`  -- the shipped built-in voice profiles, merged into one file with
  `<voice>/<tensor>` keys. Integer token arrays are cast int64 -> int32.
- `enrollment` -- `loudr-1-enrollment.safetensors` (`s3gen.tokenizer.*` S3 FSQ speech
  tokenizer + `s3gen.speaker_encoder.*` CAM++ x-vector) with the `s3gen.` prefix
  stripped; binds the framework S3Tokenizer/Campplus runtimes directly. Skipped when
  the file is absent, which yields a package without reference-audio cloning.
- `voice_encoder` -- `ve.safetensors` verbatim (256-d utterance voice encoder).

Sidecars (embedded in the GGUF, per the model spec's `sources.files`):

- `tokenizer.json`      -- copied verbatim from the checkpoint (HF tokenizers BPE,
                          vocab 2454; the text funnel normalizes text before encoding).
- `loudr_manifest.json` -- the upstream `manifest.json` verbatim; it carries the llama
  config, sampling defaults, chunking, dtype rationale and sampler exemption lists that
  the runtime needs.
- `numbers.json`, `numerals.json`, `pl_en_respell.json`, `pl_respell_rules.json`
  -- loudkit's speech-text funnel tables (the text frontend normalizes raw text before
  chunking; see src/community_models/loudr/components/loudr_speechtext.*). These do not
  ship in the Hugging Face checkpoint; they live in the loudkit repo (Apache-2.0, with
  the CMUdict notice for the generated Polish respelling tail) and are copied next to
  the checkpoint before conversion. The respelling pair is optional at runtime; the
  number/numeral tables are required.

Dtype policy: the checkpoint already stores the upstream-recommended dtypes (T3 fp16,
flow decoder estimator fp16, flow encoder/mel2wav fp32 -- mel2wav must stay fp32, fp16
produces an audible ~12 kHz NSF phase tone). The default conversion therefore uses
`--type orig` and applies no overrides. `--apply-manifest-dtypes` layers the manifest's
`dtype_map` on top of an explicit `--type` for quantized packages (e.g. `--type q8_0`),
with the fp32/fp16 pins preserved via ordered keep-type rules.

Usage:

    python tools/gguf/loudr_convert.py \
        --model-dir /path/to/loudr-1 \
        --output models/loudR-1-GGUF/loudr-1-orig.gguf \
        --converter build/debug/bin/audiocpp_gguf
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

CHECKPOINT = "loudr-1.safetensors"
# Placeholder embedding in the Llama stack that the reference engine's LlamaDecoder
# constructs but never reads at inference time (input embeddings are built by the
# conditioning layer). Dropping it keeps the package honest about what the runtime
# binds; loudkit's own loader tolerates its absence the same way.
DROPPED_TENSORS = {"tfmr.embed_tokens.weight"}

# The enrollment checkpoint and the utterance voice encoder are separate HF files;
# together they carry loudR's reference-audio voice cloning (loudkit enroll.py):
#   loudr-1-enrollment.safetensors -- s3gen.tokenizer.* (S3 FSQ speech tokenizer) and
#       s3gen.speaker_encoder.* (CAM++ 192-d x-vector), staged under the `enrollment`
#       namespace with the `s3gen.` prefix stripped so the framework runtimes bind
#       `tokenizer.*` / `speaker_encoder.*` directly.
#   ve.safetensors -- the 256-d utterance (RTC-style) voice encoder, staged verbatim
#       under `voice_encoder`.
ENROLLMENT = "loudr-1-enrollment.safetensors"
VOICE_ENCODER = "ve.safetensors"

# Ordered keep-type rules mirroring the upstream manifest dtype_map. First match wins
# (audiocpp_gguf semantics), so the estimator pin must precede the whole-flow pin.
MANIFEST_DTYPE_RULES = [
    # s3gen.flow.decoder.estimator: fp16 (EXP-011: mel corr 0.999999, no new HF energy)
    ("s3gen/flow.decoder.estimator*", "f16"),
    # s3gen.flow (encoder, projections, input embedding): fp32 (EXP-011: whole-flow fp16
    # destroys output; the damage is in the encoder)
    ("s3gen/flow*", "f32"),
    # s3gen.mel2wav: fp32 non-negotiable (EXP-003: fp16 produces an audible ~12 kHz tone
    # from the NSF cumulative phase accumulator)
    ("s3gen/mel2wav*", "f32"),
    # t3: fp16 (EXP-010); bf16 rejected upstream (no ANE datapath)
    ("t3*", "f16"),
    # Voice profiles and integer token arrays keep their staged dtype.
    ("voices/*", "orig"),
    # Enrollment weights stay fp32: the reference enroller runs fp32 CPU, and the
    # CAM++/LSTM enrollment path has no quantization budget of its own.
    ("enrollment/*", "f32"),
    ("voice_encoder/*", "f32"),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a loudr-1 / loudr-1-turbo HF checkpoint into an audio.cpp-native GGUF."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory of the Hugging Face checkpoint download (must contain the checkpoint "
        "safetensors, tokenizer.json, manifest.json, voices/, loudr-1-enrollment.safetensors "
        "and ve.safetensors (voice cloning; staged when present) and loudkit's four funnel "
        "data files: numbers.json, numerals.json, pl_en_respell.json, pl_respell_rules.json).",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output native GGUF path.")
    parser.add_argument(
        "--converter",
        type=Path,
        default=Path("build/debug/bin/audiocpp_gguf"),
        help="Path to the audiocpp_gguf converter.",
    )
    parser.add_argument(
        "--model-spec",
        type=Path,
        default=Path("model_specs/loudr.json"),
        help="loudR model spec JSON.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("build/loudr_native_gguf"),
        help="Directory for staged safetensors and sidecars.",
    )
    parser.add_argument(
        "--type",
        default="orig",
        choices=["orig", "f16", "bf16", "q8_0", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "tq2_1", "fp8_e4m3"],
        help="Main conversion type. 'orig' keeps the checkpoint's own dtypes (recommended "
        "for the parity package); pair quantized types with --apply-manifest-dtypes.",
    )
    parser.add_argument(
        "--apply-manifest-dtypes",
        action="store_true",
        help="Layer the upstream manifest dtype_map over --type via keep-type rules "
        "(estimator/t3 fp16, flow encoder + mel2wav fp32, voices orig).",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=f"Checkpoint filename inside --model-dir (default {CHECKPOINT}; "
        "loudr-1-turbo checkpoints live under their own name).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output GGUF.")
    return parser.parse_args()


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def require_dir(path):
    if not path.is_dir():
        raise NotADirectoryError(path)
    return path


def verify_checksums(model_dir):
    """Verify the checkpoint against the upstream SHA256SUMS when one is shipped."""
    sums_path = model_dir / "SHA256SUMS"
    if not sums_path.is_file():
        return
    expected = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, _, name = line.partition("  ")
        expected[name.strip().lstrip("*")] = digest.strip().lower()
    for name in (CHECKPOINT, "tokenizer.json", "manifest.json"):
        path = model_dir / name
        if name not in expected or not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected[name]:
            raise RuntimeError(f"checksum mismatch for {name}: {digest} != {expected[name]}")
    print("SHA256SUMS verified")


def stage_checkpoints(model_dir, checkpoint_name, staging):
    tensors = load_file(str(model_dir / checkpoint_name))
    t3_tensors = {}
    s3gen_tensors = {}
    for name, value in tensors.items():
        if name.startswith("t3."):
            key = name[len("t3."):]
            if key in DROPPED_TENSORS:
                continue
            t3_tensors[key] = value
        elif name.startswith("s3gen."):
            s3gen_tensors[name[len("s3gen."):]] = value
        else:
            raise KeyError(f"unrecognized top-level tensor namespace: {name}")
    if not t3_tensors or not s3gen_tensors:
        raise RuntimeError(f"checkpoint {checkpoint_name} has unexpected layout "
                           f"(t3={len(t3_tensors)}, s3gen={len(s3gen_tensors)} tensors)")
    save_file(t3_tensors, staging / "t3.safetensors")
    save_file(s3gen_tensors, staging / "s3gen.safetensors")
    return t3_tensors, s3gen_tensors


def stage_enrollment(model_dir, staging):
    """Stage the reference-audio cloning weights (optional at conversion time)."""
    enrollment_path = model_dir / ENROLLMENT
    voice_encoder_path = model_dir / VOICE_ENCODER
    if not enrollment_path.is_file() or not voice_encoder_path.is_file():
        print(f"skipping enrollment staging: {ENROLLMENT} / {VOICE_ENCODER} not in {model_dir}")
        return False
    tensors = load_file(str(enrollment_path))
    stripped = {}
    for name, value in tensors.items():
        if not name.startswith("s3gen."):
            raise KeyError(f"{ENROLLMENT}: unexpected tensor namespace: {name}")
        stripped[name[len("s3gen."):]] = value
    if not any(k.startswith("tokenizer.") for k in stripped) or not any(
        k.startswith("speaker_encoder.") for k in stripped
    ):
        raise RuntimeError(f"{ENROLLMENT} lacks tokenizer/speaker_encoder tensors")
    save_file(stripped, staging / "enrollment.safetensors")
    shutil.copyfile(voice_encoder_path, staging / "voice_encoder.safetensors")
    print(f"staged enrollment ({len(stripped)} tensors) and voice encoder")
    return True


def stage_voices(model_dir, staging):
    voices_dir = model_dir / "voices"
    if not voices_dir.is_dir():
        raise FileNotFoundError(f"no voices/ directory under {model_dir}")
    merged = {}
    names = []
    for path in sorted(voices_dir.glob("*.safetensors")):
        voice = path.stem
        names.append(voice)
        for name, value in load_file(str(path)).items():
            key = f"{voice}/{name}"
            if key in merged:
                raise RuntimeError(f"duplicate voice tensor: {key}")
            # Token id arrays ship as int64; GGUF tensors are i32.
            merged[key] = value.astype(np.int32) if value.dtype == np.int64 else value
    if not names:
        raise RuntimeError(f"no voice profiles under {voices_dir}")
    save_file(merged, staging / "voices.safetensors")
    print(f"staged {len(names)} voices, {len(merged)} tensors")
    return names


# loudkit's speech-text funnel tables (python/loudkit/models/data/). The first two are
# required by the C++ speech_text port; the Polish respelling pair is optional at runtime
# but embedded when present for exact Polish parity.
FUNNEL_SIDECARS = [
    ("numbers.json", "numbers.json"),
    ("numerals.json", "numerals.json"),
    ("pl_en_respell.json", "pl_en_respell.json"),
    ("pl_respell_rules.json", "pl_respell_rules.json"),
]


def stage_sidecars(model_dir, staging):
    require_file(model_dir / "tokenizer.json")
    require_file(model_dir / "manifest.json")
    shutil.copyfile(model_dir / "tokenizer.json", staging / "tokenizer.json")
    # Verbatim upstream manifest; the runtime reads its llama_config, sampling defaults,
    # chunking and sampler exemption lists from here.
    shutil.copyfile(model_dir / "manifest.json", staging / "loudr_manifest.json")
    for source_name, staged_name in FUNNEL_SIDECARS:
        require_file(model_dir / source_name)
        shutil.copyfile(model_dir / source_name, staging / staged_name)


def run_converter(args, staging):
    command = [
        str(args.converter),
        "--input", f"t3={staging / 't3.safetensors'}",
        "--input", f"s3gen={staging / 's3gen.safetensors'}",
        "--input", f"voices={staging / 'voices.safetensors'}",
    ]
    if (staging / "enrollment.safetensors").is_file():
        command += [
            "--input", f"enrollment={staging / 'enrollment.safetensors'}",
            "--input", f"voice_encoder={staging / 'voice_encoder.safetensors'}",
        ]
    command += [
        "--root", str(staging),
        "--output", str(args.output),
        "--type", args.type,
        "--family", "loudr",
        "--model-spec", str(args.model_spec),
    ]
    if args.apply_manifest_dtypes:
        for pattern, dtype in MANIFEST_DTYPE_RULES:
            command += ["--keep-type", f"{pattern}={dtype}"]
    if args.overwrite:
        command.append("--overwrite")
    subprocess.run(command, check=True)


def main():
    args = parse_args()
    require_dir(args.model_dir)
    require_file(args.converter)
    require_file(args.model_spec)
    model_dir = args.model_dir.resolve()
    checkpoint_name = args.checkpoint or (
        "loudr-1-turbo.safetensors"
        if "turbo" in model_dir.name
        else CHECKPOINT
    )
    require_file(model_dir / checkpoint_name)

    verify_checksums(model_dir)

    staging = args.work_dir / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    stage_checkpoints(model_dir, checkpoint_name, staging)
    stage_voices(model_dir, staging)
    stage_enrollment(model_dir, staging)
    stage_sidecars(model_dir, staging)
    run_converter(args, staging)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()