# loudR enrollment parity fixture

Vendored verbatim from the loudkit repository
(`loudkit/tests/data/enrollment`, loudkit 0.2.0, Apache-2.0 -- see
https://github.com/loudreader/loudkit). `profile.safetensors` is intentionally
omitted: it duplicates the raw `.f32`/`.i64` stage tensors in safetensors form.

`manifest.json` records each file's shape and role. `ref_audio.f32` is the
input clip (360000 samples at 24000 Hz, the fixture's `source_sample_rate`);
the remaining files are the intermediate and final tensors loudkit's
`TorchVoiceEnroller.enroll()` produces for it with the loudr-1 weights.

Used by `tests/loudr/loudr_enroll_main.cpp` to validate audio.cpp's
reference-audio enrollment stage by stage. loudkit regenerates this fixture
with its own test-suite tooling; it is self-consistent by construction (its
tests assert the same invariants).