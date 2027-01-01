#!/usr/bin/env python3
"""loudR-1 T3 parity reference: prefill + decode logits from the shipped ONNX
graphs (loudkit's own exports), so tests/loudr/t3_logits_main.cpp can compare
audio.cpp's T3 runtime stage by stage.

Usage: loudr_t3_reference.py <cases.json> <model_dir> <output.json>

cases.json: {"cases": [{"name", "text", "lang", "voice", "steps"}]}

For each case the script:
  1. encodes the text with the loudkit frontend recipe (tokenizers BPE),
  2. builds [cond | text | bos] embeddings from the safetensors checkpoint,
  3. runs t3_cond.onnx + t3_prefill.onnx, dumps the last-row logits,
  4. walks `steps` greedy decode steps through t3_step.onnx, dumping each
     step's logits and the argmax token chain.
"""
import json
import re
import sys
import unicodedata

import numpy as np
import onnxruntime as ort
from safetensors import safe_open
from tokenizers import Tokenizer

_WRAPPED_SPACE = re.compile(r"(?<! ) *[\t-\r\u0085\u2028\u2029][ \t-\r\u0085\u2028\u2029]*")
START_SPEECH = 6561
STOP_SPEECH = 6562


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



def llama3_inv_freq(head_dim, theta=500000.0, factor=8.0, low=1.0, high=4.0, old=8192):
    exponents = np.arange(0, head_dim, 2, dtype=np.float64) / head_dim
    inv_freq = 1.0 / (theta ** exponents)
    wavelen = 2.0 * np.pi / inv_freq
    low_w, high_w = old / low, old / high
    smooth = (old / wavelen - low) / (high - low)
    blended = (1.0 - smooth) * inv_freq / factor + smooth * inv_freq
    return np.where(wavelen < high_w, inv_freq,
                    np.where(wavelen > low_w, inv_freq / factor, blended)).astype(np.float32)


def rms_norm(x, weight, eps=1e-5):
    h = x.astype(np.float32)
    h = h * (1.0 / np.sqrt((h * h).mean(-1, keepdims=True) + eps))
    return weight.astype(np.float32) * h


def rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_rope(x, cos, sin):
    # x [heads, seq, hd]; cos/sin [seq, hd]
    return x * cos + rotate_half(x) * sin


def numpy_prefill_hiddens(embeds, weights):
    """loudR-1 T3 forward in numpy fp32; returns per-layer hidden states
    (each [seq, 1024]) matching audio.cpp's prefill runner capture."""
    x = embeds.astype(np.float32)
    seq = x.shape[0]
    positions = np.arange(seq, dtype=np.float32)
    inv_freq = llama3_inv_freq(64)
    freqs = np.outer(positions, inv_freq)          # [seq, 32]
    emb = np.concatenate([freqs, freqs], axis=-1)  # [seq, 64]
    cos, sin = np.cos(emb)[None], np.sin(emb)[None]  # [1, seq, 64] broadcast over heads

    causal = np.triu(np.full((seq, seq), -np.inf, dtype=np.float32), k=1)
    hiddens = []
    for layer in range(16):
        p = f"t3.tfmr.layers.{layer}."
        h = rms_norm(x, weights[p + "input_layernorm.weight"])
        q = (h @ weights[p + "self_attn.q_proj.weight"].T).reshape(seq, 16, 64).transpose(1, 0, 2)
        k = (h @ weights[p + "self_attn.k_proj.weight"].T).reshape(seq, 4, 64).transpose(1, 0, 2)
        v = (h @ weights[p + "self_attn.v_proj.weight"].T).reshape(seq, 4, 64).transpose(1, 0, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        k = np.repeat(k, 4, axis=0)  # repeat_interleave: q head h uses kv head h // 4
        v = np.repeat(v, 4, axis=0)
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(64.0) + causal
        scores = scores - scores.max(-1, keepdims=True)
        attn = np.exp(scores)
        attn /= attn.sum(-1, keepdims=True)
        out = (attn @ v).transpose(1, 0, 2).reshape(seq, 1024) @ weights[p + "self_attn.o_proj.weight"].T
        x = x + out
        h2 = rms_norm(x, weights[p + "post_attention_layernorm.weight"])
        gate = h2 @ weights[p + "mlp.gate_proj.weight"].T
        up = h2 @ weights[p + "mlp.up_proj.weight"].T
        gate_act = gate / (1.0 + np.exp(-gate.astype(np.float64))).astype(np.float32)
        x = x + (gate_act * up) @ weights[p + "mlp.down_proj.weight"].T
        hiddens.append(x.copy())
    return hiddens


def main():
    cases_path, model_dir, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(cases_path) as handle:
        cases = json.load(handle)["cases"]

    tokenizer = Tokenizer.from_file(f"{model_dir}/tokenizer.json").compile()
    provider = ["CPUExecutionProvider"]
    cond_session = ort.InferenceSession(f"{model_dir}/onnx/t3_cond.onnx", so(), provider)
    prefill_session = ort.InferenceSession(f"{model_dir}/onnx/t3_prefill.onnx", so(), provider)
    step_session = ort.InferenceSession(f"{model_dir}/onnx/t3_step.onnx", so(), provider)

    # Weight lookup: t3.* tensors from the packed checkpoint.
    weights = {}
    with safe_open(f"{model_dir}/loudr-1.safetensors", framework="np") as handle:
        for name in handle.keys():
            if name.startswith("t3."):
                weights[name] = handle.get_tensor(name)

    voices = {}
    for case in cases:
        voice = case["voice"]
        if voice not in voices:
            with safe_open(f"{model_dir}/voices/{voice}.safetensors", framework="np") as handle:
                voices[voice] = {name: handle.get_tensor(name) for name in handle.keys()}

    results = []
    for case in cases:
        if case.get("mode") == "bos_single":
            bos = (weights["t3.speech_emb.weight"][START_SPEECH]
                   + weights["t3.speech_pos_emb.emb.weight"][0])[None, None, :].astype(np.float32)
            out = prefill_session.run(None, {
                "embeds": bos,
                "positions": np.asarray([0], dtype=np.int64),
            })
            hiddens = numpy_prefill_hiddens(bos[0], weights)
            results.append({
                "name": case["name"],
                "mode": "bos_single",
                "prefill_logits": np.asarray(out[0][0, -1]).tolist(),
                "layer_hiddens": [h.reshape(-1).tolist() for h in hiddens],
                "step_logits": [],
            })
            print(f"{case['name']}: bos_single reference done")
            continue
        if case.get("mode") == "embed_prefix":
            voice = voices[case["voice"]]
            text_tokens = np.asarray(encode_text(tokenizer, case["text"], case["lang"]), dtype=np.int64)
            speaker = voice["speaker_embedding"].astype(np.float32)[None, :]
            prompt = voice["cond_prompt_tokens"].astype(np.int64)[None, :]
            emotion = np.full((1, 1), 0.5, dtype=np.float32)
            cond = cond_session.run(None, {
                "speaker_emb": speaker,
                "prompt_tokens": prompt,
                "emotion": emotion,
            })[0].astype(np.float32)
            text_rows = weights["t3.text_emb.weight"][text_tokens] + weights["t3.text_pos_emb.emb.weight"][: len(text_tokens)]
            bos = weights["t3.speech_emb.weight"][START_SPEECH] + weights["t3.speech_pos_emb.emb.weight"][0]
            embeds = np.concatenate([cond[0], text_rows, bos[None, :]], axis=0).astype(np.float32)
            take = int(case["prefix_rows"])
            embeds = embeds[:take]
            hiddens = numpy_prefill_hiddens(embeds, weights)
            results.append({
                "name": case["name"],
                "mode": "embed_prefix",
                "prefix_rows": take,
                "text_tokens": case["text_tokens"],
                "speaker_embedding": case["speaker_embedding"],
                "cond_prompt_tokens": case["cond_prompt_tokens"],
                "prefill_logits": [],
                "layer_hiddens": [h.reshape(-1).tolist() for h in hiddens],
                "step_logits": [],
            })
            print(f"{case['name']}: embed_prefix({take}) reference done")
            continue
        voice = voices[case["voice"]]
        text_tokens = np.asarray(encode_text(tokenizer, case["text"], case["lang"]), dtype=np.int64)

        speaker = voice["speaker_embedding"].astype(np.float32)[None, :]
        prompt = voice["cond_prompt_tokens"].astype(np.int64)[None, :]
        emotion = np.full((1, 1), 0.5, dtype=np.float32)
        cond = cond_session.run(None, {
            "speaker_emb": speaker,
            "prompt_tokens": prompt,
            "emotion": emotion,
        })[0].astype(np.float32)  # [1, 34, 1024]

        text_ids = text_tokens
        text_rows = weights["t3.text_emb.weight"][text_ids] + weights["t3.text_pos_emb.emb.weight"][: len(text_ids)]
        bos = weights["t3.speech_emb.weight"][START_SPEECH] + weights["t3.speech_pos_emb.emb.weight"][0]
        embeds = np.concatenate([cond[0], text_rows, bos[None, :]], axis=0).astype(np.float32)
        positions = np.arange(embeds.shape[0], dtype=np.int64)

        prefill_out = prefill_session.run(None, {"embeds": embeds[None], "positions": positions})
        logits_all = prefill_out[0][0]  # [seq, 8194]
        kv = prefill_out[1:]  # kv_k_0, kv_v_0, kv_k_1, kv_v_1, ...
        prefill_logits = logits_all[-1]

        # Greedy decode walk.
        greedy_tokens = []
        step_logits = []
        cur_k = list(kv[0::2])
        cur_v = list(kv[1::2])
        last_token = int(np.argmax(prefill_logits))
        prefill_len = embeds.shape[0]
        step = 0
        while step < case["steps"] and last_token != STOP_SPEECH:
            greedy_tokens.append(last_token)
            learned_pos = step + 1
            rope_pos = prefill_len + step
            token_emb = (weights["t3.speech_emb.weight"][last_token]
                         + weights["t3.speech_pos_emb.emb.weight"][learned_pos])[None, None, :].astype(np.float32)
            feed = {
                "embeds": token_emb,
                "position": np.asarray([rope_pos], dtype=np.int64),
            }
            for layer in range(len(cur_k)):
                feed[f"past_k_{layer}"] = cur_k[layer]
                feed[f"past_v_{layer}"] = cur_v[layer]
            out = step_session.run(None, feed)
            step_logits.append(np.asarray(out[0][0]).tolist())
            cur_k = list(out[1::2])
            cur_v = list(out[2::2])
            last_token = int(np.argmax(out[0][0]))
            step += 1

        kv_k_layers = [np.asarray(kv[i]) for i in range(0, len(kv), 2)]  # [1, 4, seq, 64]
        numpy_hiddens = numpy_prefill_hiddens(embeds, weights)
        results.append({
            "name": case["name"],
            "text": case["text"],
            "lang": case["lang"],
            "voice": case["voice"],
            "text_tokens": text_tokens.tolist(),
            "speaker_embedding": speaker[0].tolist(),
            "cond_prompt_tokens": prompt[0].tolist(),
            "prefill_len": prefill_len,
            "prefill_logits": np.asarray(prefill_logits).tolist(),
            "embeddings": embeds.tolist(),
            # [step, kv_head, head_dim] flattened, matching the C++ probe's
            # [step][kv][hd] device-tensor read order.
            "layer_keys": [np.asarray(k).transpose(2, 1, 0, 3).reshape(-1).tolist() for k in kv_k_layers],
            "layer_hiddens": [h.reshape(-1).tolist() for h in numpy_hiddens],
            "cond_row": cond[0].tolist(),
            "greedy_tokens": greedy_tokens,
            "step_logits": step_logits,
        })
        print(f"{case['name']}: prefill_len={prefill_len} argmax={int(np.argmax(prefill_logits))} "
              f"greedy={greedy_tokens[:8]}")

    with open(out_path, "w") as handle:
        json.dump({"cases": results}, handle)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    sys.exit(main())