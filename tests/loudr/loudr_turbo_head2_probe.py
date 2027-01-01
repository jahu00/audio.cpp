"""Turbo fusion parity probe: compares audio.cpp's prefill hidden and pair-0
head2 logits against the shipped ONNX graphs (t3_prefill.onnx 'hidden' output
and t3_head2.onnx). Run the C++ side with LOUDR_DEBUG_FUSION=1, which dumps
/tmp/loudr_fusion_hidden.bin and /tmp/loudr_fusion_head2.bin (raw f32).

Usage: ../venv/bin/python loudr_turbo_head2_probe.py <cases.json> <model-dir>
The case picked must be the one the C++ run used (voice/text/seed).
"""

import json
import re
import sys
import unicodedata

import numpy as np
import onnxruntime as ort
from safetensors import safe_open
from tokenizers import Tokenizer

START_SPEECH = 6561
_WRAPPED_SPACE = re.compile(r"(?<! ) *[\t-\r\u0085\u2028\u2029][ \t-\r\u0085\u2028\u2029]*")


def so():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    return opts


def encode_text(tokenizer, text, lang):
    normalized = unicodedata.normalize("NFKD", text.lower())
    normalized = normalized.replace("[", " ").replace("]", " ")
    normalized = _WRAPPED_SPACE.sub(" ", normalized)
    tagged = f"[{lang}]{normalized}".replace(" ", "[SPACE]")
    return [255] + tokenizer.encode(tagged).ids + [0]


def main():
    cases_path, model_dir = sys.argv[1], sys.argv[2]
    with open(cases_path) as handle:
        cases = json.load(handle)["cases"]
    case = next(c for c in cases if "emma" in str(c.get("name", c.get("id", ""))))

    tokenizer = Tokenizer.from_file(f"{model_dir}/tokenizer.json").compile()
    provider = ["CPUExecutionProvider"]
    cond_session = ort.InferenceSession(f"{model_dir}/onnx/t3_cond.onnx", so(), provider)
    prefill_session = ort.InferenceSession(f"{model_dir}/onnx/t3_prefill.onnx", so(), provider)
    head2_session = ort.InferenceSession(f"{model_dir}/onnx/t3_head2.onnx", so(), provider)

    weights = {}
    with safe_open(f"{model_dir}/loudr-1-turbo.safetensors", framework="np") as handle:
        for name in handle.keys():
            if name.startswith("t3."):
                weights[name] = handle.get_tensor(name)

    with safe_open(f"{model_dir}/voices/{case['voice']}.safetensors", framework="np") as handle:
        voice = {name: handle.get_tensor(name) for name in handle.keys()}

    text_tokens = np.asarray(encode_text(tokenizer, case["text"], case["lang"]), dtype=np.int64)
    speaker = voice["speaker_embedding"].astype(np.float32)[None, :]
    prompt = voice["cond_prompt_tokens"].astype(np.int64)[None, :]
    emotion = np.full((1, 1), 0.5, dtype=np.float32)
    cond = cond_session.run(
        None, {"speaker_emb": speaker, "prompt_tokens": prompt, "emotion": emotion}
    )[0].astype(np.float32)
    text_rows = (
        weights["t3.text_emb.weight"][text_tokens]
        + weights["t3.text_pos_emb.emb.weight"][: len(text_tokens)]
    )
    bos = weights["t3.speech_emb.weight"][START_SPEECH] + weights["t3.speech_pos_emb.emb.weight"][0]
    embeds = np.concatenate([cond[0], text_rows, bos[None, :]], axis=0).astype(np.float32)
    print("embeds:", embeds.shape)

    out = prefill_session.run(
        None,
        {"embeds": embeds[None], "positions": np.arange(len(embeds), dtype=np.int64)},
    )
    names = [o.name for o in prefill_session.get_outputs()]
    onnx_hidden = np.asarray(out[names.index("hidden")], dtype=np.float64)
    onnx_logits = np.asarray(out[names.index("logits")], dtype=np.float64)
    print("onnx hidden shape:", onnx_hidden.shape)
    if onnx_hidden.ndim == 3:
        onnx_hidden = onnx_hidden[0, -1]
    onnx_hidden = onnx_hidden.reshape(-1)
    last_logits = onnx_logits.reshape(-1, onnx_logits.shape[-1])[-1]
    print("prefill argmax (expect first token):", int(np.argmax(last_logits)))

    first_id = 3704  # pair-0 first token from the C++/loudkit token stream
    head2_out = head2_session.run(
        None,
        {"hidden": onnx_hidden.astype(np.float32)[None, :], "first_id": np.asarray([first_id], dtype=np.int64)},
    )
    ref_head2 = np.asarray(head2_out[0], dtype=np.float64).reshape(-1)
    print("onnx head2 argmax:", int(np.argmax(ref_head2)))

    cpp_hidden = np.fromfile("/tmp/loudr_fusion_hidden.bin", dtype=np.float32).astype(np.float64)
    cpp_head2 = np.fromfile("/tmp/loudr_fusion_head2.bin", dtype=np.float32).astype(np.float64)
    print("cpp hidden size:", cpp_hidden.size, " cpp head2 size:", cpp_head2.size)

    if cpp_hidden.size == onnx_hidden.size:
        print("hidden max abs diff: %.3e" % np.abs(cpp_hidden - onnx_hidden).max())
    else:
        print("hidden SIZE MISMATCH: cpp %d vs onnx %d" % (cpp_hidden.size, onnx_hidden.size))
    if cpp_head2.size == ref_head2.size:
        diff = np.abs(cpp_head2 - ref_head2)
        print("head2 logits max abs diff: %.3e" % diff.max())
        print("head2 argmax cpp:", int(np.argmax(cpp_head2)), " onnx:", int(np.argmax(ref_head2)))
        top = np.argsort(-ref_head2)[:6]
        print("onnx top-6:", [(int(i), round(float(ref_head2[i]), 3)) for i in top])
        print("cpp  top-6:", [(int(i), round(float(cpp_head2[i]), 3)) for i in top])
    else:
        print("head2 SIZE MISMATCH: cpp %d vs onnx %d" % (cpp_head2.size, ref_head2.size))


if __name__ == "__main__":
    main()