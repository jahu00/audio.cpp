# loudR-1 (community model)

[loudR-1](https://huggingface.co/loudreader/loudr-1) from the
[loudkit](https://github.com/loudreader/loudkit) project is a compact multilingual
TTS model (24 kHz output, 25 Hz speech tokens, Apache-2.0): a Llama-style **T3**
token generator (16 layers, grouped-query attention, a 32-query perceiver over the
voice/speaker conditioning), a **conditional-flow-matching S3Gen** decoder
(shared with Chatterbox/Chatterbox Turbo in this codebase), and a **HiFT/NSF**
vocoder. It ships 64 built-in voice profiles across ten languages
(en, es, de, pt, fr, it, pl, nl, sv, da), and clones a voice from a short
reference recording via loudkit's enrollment recipe (see
[Voice cloning](#voice-cloning)).

**Status: experimental.** Both the loudr-1 base model and loudr-1-turbo
(`fusion_mtp2` two-token decode) load and generate audio end to end, validated
bit-close against the loudkit Python reference (see
[Parity](#parity-and-validation) below). Long-form text is handled the way
loudkit does it: text splits at prose boundaries into window-sized chunks (a
port of `frontend/chunking.py`, including the abbreviation/mid-sentence-period
hold rules), each chunk renders under its own derived seed
(`_derive(seed, 16 + i)`) with a six-token speech-token carry from the previous
chunk, and the edge-faded renders concatenate (0.02 s raised-cosine fade, the
bit-exact conformance ramp). Runs on the CPU and Vulkan backends (validated on
an AMD RX 7900 XTX; see [Performance](#performance)); CUDA and Metal are not
yet exercised. This family lives under `community_models` rather than the core
model tree until it carries that full backend coverage. Not yet supported:

- **Post-enrollment voice storage** — every cloning request re-derives the
  profile from the reference audio (cached per session by audio content); there
  is no on-disk voice registry yet.

## Packaging: convert the upstream checkpoint

loudR-1 publishes its weights as safetensors on Hugging Face; there is no
third-party GGUF to repack.
[`tools/gguf/loudr_convert.py`](../../tools/gguf/loudr_convert.py) converts the
checkpoint into one self-contained, audio.cpp-native GGUF:

- T3, S3Gen (flow + `mel2wav` HiFT), and the 64 voice profiles move into this
  project's `/`-delimited packed-GGUF namespace convention (`t3/`, `s3gen/`,
  `voices/`). The S3Gen tensor names are exactly what the shared S3Gen flow /
  HiFT-vocoder loader already expects, so that loader runs unmodified.
- The checkpoint's dtype map is respected: `t3` f16, `s3gen.flow` f32 with the
  estimator in f16, `s3gen.mel2wav` **f32** (fp16 mel2wav produces an audible
  ~12 kHz NSF phase artifact — the manifest ships these dtypes deliberately).
- `tokenizer.json` and `manifest.json` are embedded as sidecars; the model spec
  (`model_specs/loudr.json`) is embedded in the GGUF.
- loudkit's four speech-text funnel tables (`numbers.json`, `numerals.json`,
  `pl_en_respell.json`, `pl_respell_rules.json` — the number/date/letter
  grammars, the Unicode numeral fold and the Polish respelling lexicons) are
  embedded as sidecars too. They do not ship in the Hugging Face checkpoint;
  copy them from the loudkit repo (`python/loudkit/models/data/`, Apache-2.0
  with the CMUdict notice for the generated Polish tail) into the model
  directory before converting. The respelling pair is optional at runtime
  (an absent lexicon only disables Polish loanword respelling); the number and
  numeral tables are required.
- Token arrays in the voice profiles are cast int64→int32; `prompt_mel` ships
  mel-first and the converter transposes it to frames-first.
- The two reference-cloning weight files are staged when present: the HF
  `loudr-1-enrollment.safetensors` (S3 FSQ speech tokenizer + CAM++ 192-d
  x-vector) under the `enrollment` namespace with the `s3gen.` prefix stripped,
  and `ve.safetensors` (the 256-d utterance voice encoder) verbatim under
  `voice_encoder`. Both stay fp32 (the reference enroller runs fp32 CPU, and
  the enrollment path has no quantization budget of its own); together they add
  ~528 MB. A package converted without them still loads and serves the built-in
  voices; a cloning request then fails with a reconversion hint. The spec
  declares both as `optional_tensors`.

### Converting it yourself

```bash
# 1. Build the converter
cmake --build build/debug --parallel --target audiocpp_gguf

# 2. Download the checkpoint (~11 GB)
hf download loudreader/loudr-1 --local-dir models/loudr-1

# 3. Copy loudkit's funnel tables next to the checkpoint (see above)
cp loudkit/python/loudkit/models/data/{numbers,numerals,pl_en_respell,pl_respell_rules}.json models/loudr-1/

# 4. Convert (orig dtype keeps the checkpoint's f16/f32 split)
python3 tools/gguf/loudr_convert.py \
    --model-dir models/loudr-1 \
    --output models/loudR-1-GGUF/loudr-1-orig.gguf \
    --converter build/debug/bin/audiocpp_gguf \
    --work-dir /tmp/loudr-convert --overwrite
```

Verify with `build/debug/bin/audiocpp_gguf --inspect models/loudR-1-GGUF/loudr-1-orig.gguf`
(expect `embedded_sidecars=true` with six sidecars, `embedded_model_spec=true`,
and `t3`/`s3gen`/`voices` namespaces; ~730 MB base, ~764 MB with the funnel
tables — the 6.5 MB Polish respelling lexicon is the bulk of it).

For loudr-1-turbo, download `loudreader/loudr-1-turbo` and pass its directory:
the converter picks the turbo checkpoint by name, and the runtime selects the
`fusion_mtp2` pair loop from the embedded manifest (`decode.mode`,
`format_version 2`); a mode/weights mismatch is refused at load time in either
direction.

## Quick Start

```bash
audiocpp_cli --task tts --family loudr \
    --model models/loudR-1-GGUF/loudr-1-orig.gguf \
    --text "Hello from loudR." --request-option voice_id=joe --out out.wav

# ... or clone a voice from a reference recording:
audiocpp_cli --task tts --family loudr \
    --model models/loudR-1-GGUF/loudr-1-orig.gguf \
    --text "Hello from my voice." --voice-ref reference.wav --out out.wav
```

## Request Options (use with `--request-option`)

| Option | Default | Meaning |
|---|---|---|
| `voice_id` | `joe` | Built-in voice from the 64 shipped profiles. |
| `seed` | random | Generation seed. loudR renders are seeded per render (Philox), so the same seed, text and voice reproduce the same speech tokens. |
| `temperature` | `0.8` | T3 sampling temperature; must be > 0. |
| `max_tokens` | `255` | Maximum generated speech tokens per window (the checkpoint's window size). Longer texts are chunked at prose boundaries and the windows are rendered and joined automatically. |
| `language` | `en` | Language tag (`en`, `es`, `de`, `pt`, `fr`, `it`, `pl`, `nl`, `sv`, `da`). |

Session option (use with `--session-option`):

| Option | Default | Meaning |
|---|---|---|
| `loudr.weight_type` | `f32` | S3Gen weight storage. `f32` keeps the flow on the reference's fp32 datapath — the checkpoint stores the flow estimator in fp16, and GPU backends compute mixed fp16-weight matmuls at reduced precision, which the HiFT NSF phase accumulator amplifies into an audible divergence (waveform corr vs the CPU render: 0.94 native, 0.9999 f32). `native` keeps the checkpoint's fp16 storage (~143 MB less RAM/VRAM) for memory-bound deployments. T3 always runs float32 regardless. |

Sampling follows loudkit's LR-SAMPLER-v1 (repetition penalty 1.2 and min-p 0.05
come from the checkpoint manifest; the manifest's pause-token exemptions and EOS
floor are honored). `min_p`/`repetition_penalty` are not exposed as request
options; they track the manifest defaults.

## Streaming

`--mode streaming` publishes each rendered window as its render completes
(loudkit's stream granularity: one event per window, edge-faded, concatenated
joins are byte-identical to the offline output). A long passage therefore
starts playing after its first window instead of after the last one; the
per-window seeds, carry and postprocess ladder are exactly the offline path's,
so a repeated stream is deterministic and matches `--mode offline` bit for
bit. The model is not causal *within* a window — T3 must finish the window
before its flow/vocoder render — so the event granularity is the window, not
the token.

## Voices

64 built-in profiles, each carrying a speaker embedding, perceiver prompt tokens,
prompt mel, and flow embedding:

anders, anja, antoine, astrid, beatriz, bram, caio, carmen, clara, colette, daan,
dante, darkman, dave, diego, elena, elise, emma, erik, ewa, freja, giulia, gosia,
henri, henry, ines, javier, joe, jonas, joost, julien, kathleen, kerstin, linnea,
lorenzo, lucy, lukas, marek, margot, matteo, mette, mikkel, miles, nathalie, nils,
oliver, oscar, paola, pilar, pim, rafael, rasmus, sander, selma, signe, silvia,
sophie, soren, stefan, thorsten, tiago, tomasz, tugao, zofia.

Voices with shorter prompt profiles (e.g. `emma`: 231 prompt tokens) are padded to
the model's static conditioning window exactly like loudkit's `frame_windows`, so
every voice renders with the same 493-token flow row.

## Voice cloning

Pass a reference recording with `--voice-ref <wav>` (or `voice_ref` in a JSON
request); the session enrolls it and renders with the derived profile. The
enrollment is a port of loudkit's `enroll.py` (`models/enroll.py`), which the
shipped profiles were themselves derived with:

- the reference is resampled to 24 kHz with loudkit's torchaudio
  `sinc_interp_hann` law; the prompt uses the first 10 s, the speaker embedding
  reads the whole clip;
- the S3 FSQ speech tokenizer (`tokenizer.*` from the enrollment checkpoint)
  turns the capped clip into 25 Hz speech tokens aligned with the 24 kHz
  matcha log-mel at two mel frames per token (the S3Gen flow conditioning), and
  the first 6 s into up to 150 perceiver prompt tokens (the T3 conditioning);
- the CAM++ speaker encoder produces the 192-d flow embedding;
- the utterance (RTC-style) voice encoder — librosa-trimmed 16 kHz audio →
  40-bin power mel → 160-frame partials at stride 77 → 3×256 LSTM → ReLU(proj)
  → per-partial L2 norm → mean → L2 norm — produces the 256-d speaker
  embedding. This stage carries its own exact-f64-DFT mel: the shared mel
  frontend's f32 rounding lands within the reference's noise floor only with a
double-precision transform.

loudkit's preflight applies verbatim: mono, finite, 1–30 s, peak ≥ 1e-4,
positive sample rate. The enrolled profile is cached per session by reference
content, so repeated requests over one recording pay enrollment once. Note that
loudkit's own `lk.enroll()` runs an optional third-party "studio" cleanup by
default (`studio=True` on torch devices); this port enrolls the recording as
given, matching `studio=False` / the library-internal `TorchVoiceEnroller`.

## Performance

Measured on an AMD Radeon RX 7900 XTX (RADV / Mesa 25.2.8, Vulkan SDK
1.4.363), 8-core CPU host, Release build, one session, seed fixed:

| Model | Request (22.9 s of audio) | Steady-state render | RTF |
|---|---|---|---|
| loudr-1-turbo | 4-sentence prose passage | 6.70–6.81 s across 6 identical requests | ~0.30 |
| loudr-1 (base) | same | 3.60–3.65 s | ~0.16 |

Retained VRAM stabilises after the first request: ~1.3 GB above the desktop
baseline, flat across repeated same-size requests (no growth). The base model
rendering faster than turbo is a `fusion_mtp2` characteristic — the pair loop's
host-side head2/fuse arithmetic costs more than the halved step count saves on
this GPU; both are far under the 1.0 bar.

## Parity and validation

Validated against loudkit 0.2.0 on CPU (same seed → same output):

- **Text tokens**: 13/13 frontend reference cases (grapheme-BPE, NFKD+lower,
  wrapped-space collapse, `[SPACE]`/language-tag framing).
- **T3 logits**: an ONNX-reference harness (`tests/loudr/`) checks every layer's
  K/hidden states, the prefill logits, and greedy decode steps — max deviation
  ~3e-4, greedy chains followed (`tests/loudr/t3_parity_cases.json`).
- **Sampled tokens**: identical to loudkit at the same seed (e.g. 29/29 tokens
  for a short sentence).
- **Text funnel**: the full `speech_text` pipeline (ports of loudkit's
  `numbers.py`, `dates.py`, `letters.py` and `speechtext.py`) is parity-verified
  against loudkit — 9,661 number/date/letter conformance + fuzz cases and 710
  speech cases, 0 mismatches across all ten languages
  (`tests/loudr/loudr_numbers_compare.py`, `loudr_speechtext_compare.py`).
  The engine normalizes the whole request text before the chunker, exactly
  like loudkit's `engine._stream`; an end-to-end check with numbers, a date,
  an acronym and a currency symbol ("On March 7, 2026, NATO spent $3.5
  billion on 12 radar systems.") matches loudkit 154/154 tokens at waveform
  correlation 0.99998.
- **Audio**: flow mel correlation 1.000000; waveform correlation 0.9999–0.99998
  against loudkit's fp32 reference across three voices and several text lengths
  (default `f32` S3Gen storage; the residual is fp32 accumulation order between
  ggml and torch). loudkit's deterministic Philox noise fields (per-stage
  derived seeds, Box-Muller gaussian fields) are reproduced exactly.
- **Vulkan** (RX 7900 XTX): identical sampled token streams to the CPU render
  on every parity case (short, funnel-normalized, and the nine-chunk turbo
  passage); waveform correlation 0.9997–0.9998 against the CPU render at the
  default `f32` storage (with `loudr.weight_type=native` the GPU flow runs at
  reduced precision — see the session option table above). A→B→A batch runs
  are bit-identical in-session and against fresh processes. The nine-chunk
  trim-mode parity case above also renders token-identical on Vulkan.
- **loudr-1-turbo** (`fusion_mtp2`): identical token streams to loudkit —
  77/77 tokens (39 decode pairs) for a single-sentence emma case, exercising
  the pair invariants (one position per pair, either head may stop, sampler
  step counts tokens) plus the `head2`/`fuse` slot arithmetic (head2 logits
  match the ONNX `t3_head2` graph to ~1e-4). Waveform correlation 0.9999
  against loudkit's fp32 reference.
- **Long-form chunking**: token streams identical to loudkit's joined output
  on multi-window texts — 229/229 tokens (2 chunks, pair-aligned prefix
  carry) and 1813/1813 tokens (13 chunks, 72 s of audio) for turbo; 233/233
  tokens (2 chunks, per-token prefix carry) for the base model. Waveform
  correlations 0.9998–0.9999. The chunker itself matches loudkit's
  `split_text` on every test input (including a 13-chunk passage). A
  nine-chunk number/date-heavy passage matches 1132/1132 tokens against
  loudkit's default (trim-mode) output.
- **Reference-audio enrollment**: every stage of loudkit's committed enrollment
  fixture (`tests/loudr/fixtures/enrollment`, vendored from loudkit 0.2.0) is
  reproduced by `tests/loudr/loudr_enroll_main.cpp` — the 24k→16k resampled
  waveforms and the trimmed voice-encoder input bit-exact, both FSQ token rows
  (250 prompt + 150 cond) exactly, the matcha/S3/Kaldi frontends at the
  reference's own f32 noise floor (≤1.1e-3), the CAM++ flow embedding within
  1.3e-5 and the utterance speaker embedding within 1.6e-7. End to end, an
  enrolled-voice render matches loudkit (enrolled with `studio=False`): 206/206
  tokens at waveform correlation 0.999995 (base/CPU), 173/173 at 0.999983
  (turbo/Vulkan), and a number/date sentence matches 216/216 at 0.999809.
- **Postprocess detectors**: loudkit's inspect/retry/trim layer is ported
  (`components/loudr_postprocess.*` — trailing-filler, terminal-echo,
  desperation, ended-tail, repetition-loop, stall and dropout detectors, the
  condemned-window retry ladder under derived seeds, and the trailing trim),
  parity-verified against loudkit's shared conformance fixture and eos_peak
  vectors: 1,619 cases including 1,500 fuzz, 0 mismatches
  (`tests/loudr/loudr_postprocess_compare.py`). The sampler now also tracks
  the stop-token probability peak the detectors anchor on; the sampling-law
  scalars run in double end to end (loudkit computes the law in numpy
  float64 — a float round-trip moves the stop probability into the range the
  detector thresholds resolve).

One known upstream variance: loudkit's torch-CPU backend runs T3 in fp16, whose
logits differ from its fp32 ONNX export by up to ~3.0 — close sampled calls can
differ between loudkit's own backends. audio.cpp computes T3 in fp32 and matches
the fp32 ONNX reference exactly.

## Checkpoints

| Model | Source | License |
|---|---|---|
| loudR-1 (T3 + S3Gen + 64 voices) | [`loudreader/loudr-1`](https://huggingface.co/loudreader/loudr-1) | Apache-2.0 |
| loudR-1-turbo | [`loudreader/loudr-1-turbo`](https://huggingface.co/loudreader/loudr-1-turbo) | Apache-2.0 (supported: `fusion_mtp2` pair decode) |

## Vendored data

`tests/loudr/fixtures/enrollment/` vendors loudkit's enrollment parity fixture
(`tests/data/enrollment` in the loudkit repo, Apache-2.0): the reference clip
plus every intermediate and final tensor its `TorchVoiceEnroller.enroll()`
produces for it. It is the stage-by-stage parity spec for the enrollment port
(see [Parity](#parity-and-validation)); `profile.safetensors` is omitted as a
duplicate of the raw stage tensors.

The GGUF embeds four data tables from the
[loudkit](https://github.com/loudreader/loudkit) repo
(`python/loudkit/models/data/`, Apache-2.0, Copyright 2026 LoudReader):
`numbers.json`, `numerals.json`, `pl_en_respell.json` and
`pl_respell_rules.json`. They are the reference engine's text-funnel tables;
the C++ `speech_text` port reads them so normalization matches loudkit exactly.

`pl_en_respell.json` is generated from CMUdict and is a derived work, so its
notice reproduces here as the license requires:

> CMUdict (Carnegie Mellon Pronouncing Dictionary)
> Copyright (C) 1993-2015 Carnegie Mellon University. All rights reserved.
>
> Redistribution and use in source and binary forms, with or without
> modification, are permitted provided that the following conditions
> are met:
>
> 1. Redistributions of source code must retain the above copyright
>    notice, this list of conditions and the following disclaimer.
>    The contents of this file are deemed to be source code.
>
> 2. Redistributions in binary form must reproduce the above copyright
>    notice, this list of conditions and the following disclaimer in
>    the documentation and/or other materials provided with the
>    distribution.
>
> THIS SOFTWARE IS PROVIDED BY CARNEGIE MELLON UNIVERSITY ``AS IS'' AND
> ANY EXPRESSED OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
> THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
> PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL CARNEGIE MELLON UNIVERSITY
> NOR ITS EMPLOYEES BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
> SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
> LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
> DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
> THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
> (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
> OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.