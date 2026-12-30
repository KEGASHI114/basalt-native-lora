"""Generate a tiny A/B training fixture and check a local Basalt export."""

import argparse
import hashlib
import json
import math
from itertools import accumulate
from pathlib import Path


BASE_SHA256 = "70435cdeaa6df633b8244d4b0ae115926338e8c713f7007f22d8def74e6b73c6"
ORIGIN = "basalt_native_quantized_scratch"
ORDER = "gguf_interleaved_native"
TOKENS = [32, 33]  # A and B in the target pack
WORDS = ("xzz", "zzx", "zxz", "xxz")
BATCH_SIZE = 2
UPDATES = len(WORDS) // BATCH_SIZE


def sample(index, word):
    """Keep message contents plain and expose special tokens only in the template."""
    parts = [
        "<|im_start|>system\n",
        "Reasoning effort is set to high.",
        "<|im_end|>\n",
        "<|im_start|>user\n",
        f"Does the string '{word}' start with x? Answer A for yes or B for no. "
        "Return just one letter.",
        "<|im_end|>\n",
        "<|im_start|>assistant\n",
        "<think>",
    ]
    prompt = "".join(parts)
    ends = list(accumulate(len(part.encode("utf-8")) for part in parts))
    target = 0 if word.startswith("x") else 1
    return {
        "split": "train",
        "item_id": f"string-{index}",
        "adapter_name": "toy",
        "schedule_idx": index,
        "epoch": 1,
        "step_idx": index // BATCH_SIZE,
        "slot_in_batch": index % BATCH_SIZE,
        "prompt_text": prompt,
        "prompt_plain_byte_spans": [[ends[0], ends[1]], [ends[3], ends[4]]],
        "prompt_cut_byte_offsets": ends[:-1],
        "input_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "legal_token_ids": TOKENS,
        "target_legal_idx": target,
        "target_token_id": TOKENS[target],
    }


def write_json(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, indent=2)
        stream.write("\n")


def make(run):
    run.mkdir(mode=0o700)
    data = run / "samples.jsonl"
    with data.open("x", encoding="utf-8", newline="\n") as stream:
        for index, word in enumerate(WORDS):
            stream.write(json.dumps(sample(index, word)) + "\n")

    # Use the built-in C8-C preset and the default seven projection targets.
    write_json(run / "train.json", {
        "mode": "c8_train",
        "arm_id": "C8-C",
        "base_model_sha256": BASE_SHA256,
        "task_run_id": "toy-strings",
        "adapter_name": "toy",
        "generation_id": 1,
        "init_seed": 101,
        "decode_seed": 102,
        "rank": 8,
        "alpha": 16,
        "max_thinking_tokens": 4096,
        "max_gap_tokens": 8,
        "max_kv_cells": 8192,
        "batch_size": BATCH_SIZE,
        "num_epochs": 1,
        "planned_updates": UPDATES,
        "lr": 0.0001,
        "run_gate1_zero_init_parity": True,
        "run_post_train_disable_parity": True,
        "data_jsonl": str(data),
        "out_dir": str(run / "train"),
        "save_ckpt_at_planned_step": UPDATES,
        "save_ckpt_path": str(run / "toy.bslt"),
        "peft_export_dir": str(run / "adapters" / "toy"),
    })
    print(f"Created {run / 'train.json'} and {data}")


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def require_fields(path, expected):
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    for key, value in expected.items():
        actual = result.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"{path.name} expected {key}={value!r}, got {actual!r}")
    return result


def check(run):
    adapter = run / "adapters" / "toy"
    identity = {
        "adapter_name": "toy",
        "generation_id": 1,
        "base_model_sha256": BASE_SHA256,
        "adapter_config_sha256": digest(adapter / "adapter_config.json"),
        "adapter_model_safetensors_sha256": digest(adapter / "adapter_model.safetensors"),
    }
    expected = {
        **identity,
        "arm_id": "C8-C",
        "loss_mode": "ce2",
        "gdn_channel_order": ORDER,
        "planned_updates": UPDATES,
        "effective_updates_applied": UPDATES,
    }
    summary = require_fields(run / "train" / "c8_train_summary.json", {
        **expected,
        "task_run_id": "toy-strings",
        "valid_samples_trained": len(WORDS),
        "skipped_samples_missing_boundary": 0,
        "gate1_zero_init_passed": True,
        "post_train_disable_passed": True,
        "saved_ckpt_sha256": digest(run / "toy.bslt"),
    })
    delta = summary.get("post_train_trained_delta_max_abs_248320")
    if type(delta) not in (float, int) or not math.isfinite(delta) or delta <= 0:
        raise ValueError("No finite, nonzero difference between trained and base logits")
    require_fields(adapter / "basalt_provenance.json", {
        **expected,
        "step": UPDATES,
        "training_origin": ORIGIN,
    })
    allowlist = {
        "allowed_adapters": [{
            **identity,
            "training_origin": ORIGIN,
            "expected_effective_gdn_channel_order": ORDER,
        }],
    }
    path = run / "allow.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != allowlist:
            raise ValueError("Existing allow.json does not match this export")
    else:
        write_json(path, allowlist)
    print("Export checks passed. Expected content_sha256="
          + identity["adapter_model_safetensors_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("make", "check"))
    parser.add_argument("run", type=Path, help="new directory for make, existing run for check")
    args = parser.parse_args()
    try:
        (make if args.action == "make" else check)(args.run.resolve())
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.action} failed: {error}\n")
