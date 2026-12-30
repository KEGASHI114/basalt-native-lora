# Train, export and load a toy adapter

Four made-up strings map to A if they start with `x` and B otherwise.
Each batch has two strings. The native trainer creates a fresh rank-8 adapter,
takes two optimizer steps and exports a checkpoint and a PEFT directory.
The exercise checks the adapter lifecycle. Four strings cannot establish
model quality.

The fixture and export checker use only Python 3.9+ and run on CPU. The
training and loading commands require a CUDA build and a matching model.
This particular example has not been run end to end on a GPU.

## 1. Generate the inputs

Start Bash in the repository root and use the same terminal throughout.
Keep the output directory private and outside the checkout. The helper
creates a new directory and refuses to overwrite an existing one.

```bash
WORK=$(mktemp -d) &&
RUN="$WORK/strings" &&
python3 examples/prepare.py make "$RUN"
```

Inspect `$RUN/samples.jsonl` and `$RUN/train.json`. The pack tokenizer reads
the text, plain byte ranges and special-token boundaries. The labels use
token IDs 32 and 33. The built-in `C8-C` preset applies the adapter at the
answer boundary and computes cross-entropy over the two labels. The driver
defaults to seven projections across layers 37 and 39.

## 2. Check the model and train

Supply your own Qwen4-35B-A3B MXFP8 Basalt pack. This trainer pins one
specific file digest. Use a single GPU that fits all experts, the full KV
pool and training buffers. The pack alone is about 62 GB on disk.
Set `MODEL` to the actual file path and override `BIN` if your executable
is elsewhere. The checksum command reads the entire file.

```bash
MODEL=/path/to/Qwen4-35B-A3B-MXFP8.basalt
BIN=${BIN:-"$PWD/bin/basalt"}
PROFILE="$PWD/data/profiles/qwen4exp-40x256.prof"
BASE=70435cdeaa6df633b8244d4b0ae115926338e8c713f7007f22d8def74e6b73c6
COMMON=(
  --model "$MODEL" --expert-profile "$PROFILE" --gpu 0
  --max-context 131072 --kv fp16 --kv-pool full --ple-io ram
  --expert-cache -1 --prompt-cache 0 --spec 0 --short-read 16384
  --reproducible
)

printf '%s  %s\n' "$BASE" "$MODEL" | sha256sum --check --strict - &&
  "$BIN" "${COMMON[@]}" --lora-train-c23 "$RUN/train.json" &&
  python3 examples/prepare.py check "$RUN"
```

Continue only after `Export checks passed`. The checker requires all four
samples, both updates, exact zero-init and disabled-adapter parity, and a
finite nonzero change in logits with the trained adapter enabled. It
compares the hashes of `toy.bslt`, `adapter_config.json` and
`adapter_model.safetensors` with the training summary, and matches the
adapter files against `basalt_provenance.json`. It then writes a local
allowlist for this one export. Use it only with outputs you produced and
trust. Matching local hashes cannot establish who created a file.

If a step fails, inspect `$RUN/train/c8_train_summary.json` if available
and the process output. A skipped sample can mean the model did not reach
the answer boundary within the token budget. Keep the failed run for
inspection and start from step 1 in a new directory for a fresh trial.

## 3. Load and unload in a fresh process

Use the same verified model file. This starts the local line protocol on
standard input and output.

```bash
BASALT_BASE_SHA256="$BASE" BASALT_LORA_WHITELIST_JSON="$RUN/allow.json" \
  "$BIN" --serve "${COMMON[@]}" --max-running 1 \
  --ppl-out "$RUN/scores.bin" --lora-root "$RUN/adapters"
```

Wait for `READY`. Enter the following lines in the running process, one at
a time, waiting for each reply.

```text
LORA LOAD 1 toy
LORA UNLOAD 1 drain
QUIT
```

1. Check that the load reply begins with `LORA OK 1 adapter_id=`, reports
   `published_generation_id=1` and `gdn_order=gguf_interleaved_native`,
   and gives the same `content_sha256` as the export checker.
2. The unload reply should be `LORA OK 1`. On an error, quit and inspect
   the message before proceeding.
3. `QUIT` closes the process. Loading registers the adapter. A separate
   generation request is needed to produce an answer with it.
