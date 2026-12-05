# Running Inkling-2-Mini in Q-Volta

Model file: `inkling2-mini-q3a5.qv` (9.89 GiB; experts 3-bit, attention 5-bit, embeddings 4-bit; produced by `tools/convert_inkling.py --profile q3a5`, see INKLING_FORMAT.md).
Tokenizer and chat template come from the original repository (`thinkingmachines/Inkling-2-Mini`: `tokenizer.json`, `chat_template.jinja`).

```bash
# OpenAI / llama-server compatible server on the V100
CUDA_VISIBLE_DEVICES=0 ./build/qv_server --model inkling2-mini-q3a5.qv --tokenizer Inkling-2-Mini/tokenizer.json \
    --backend cuda --kv int4 --max-ctx 131072 --port 8080
# CPU backend (AVX2, 32 threads)
./build/qv_server --model inkling2-mini-q3a5.qv --tokenizer Inkling-2-Mini/tokenizer.json --backend cpu --threads 32
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

## Image input
`inkling2-mini-vision.qv` (0.64 GB fp16, `python3 -I tools/convert_inkling_vision.py Inkling-2-Mini inkling2-mini-vision.qv`) next to the model is picked up automatically (`--vision-file PATH` to point elsewhere). Then
`{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` parts work in `/v1/chat/completions` (streaming too); see docs/INKLING_VISION.md for sources, limits and the security flags. Measured
through the server on the V100 (Q3A5, int4 KV): time to first token with a 224x224 image (59 prompt tokens) 0.22 s, 512x512 (192 tokens) 0.32 s, 1024x1024 (699 tokens) 0.71 s, text-only 18 tokens 0.15 s;
decode speed is unchanged (about 120 tok/s). VRAM: +0.64 GB for the vision weights, plus transient encoder buffers while an image is encoded.

## Measured through the server (Tesla V100, int4 KV, 2026-11-22, single requests, one run each)
| request | result |
|---|---|
| 31-token prompt, 256 new tokens | decode **120.3 tok/s** |
| 16,045-token prompt (default prefill chunk), 32 new tokens | prefill **1,924 tok/s**, decode 110.7 tok/s |
| load time | 28.7 s |

Engine-level numbers (CUDA graph, synthetic KV at long positions, `docs/INKLING_ENGINE.md`): decode 122 tok/s at ctx 25, 101 at 32K, 76 at 128K, 57 at 256K; prefill 2,764 tok/s at 4K with chunk 4096 (`--prefill-chunk 4096`; not measured through the server); largest context that fits with int4 KV about 580K tokens.
The server tokenizer was checked against the Hugging Face `tokenizers` library on a mixed English/Russian/code string: identical ids.

## Not available / caveats
- **No MTP (speculative) decoding for Inkling yet**: the draft-head graph is not specified by the Hugging Face reference (see INKLING_SPEC.md section 14); expect ~120 tok/s plain, not the 2-3x that Qwen gets from MTP.
- Decode is latency-bound (many short kernels, about a third of the HBM bandwidth bound): kernel fusion is the next speedup, not shown here.
- Quality: Q3A5 is a 3-bit expert quantization; on held-out text its NLL is 1.4643 vs 1.4479 for the fp32 reference (README text 1.7620 vs 1.7561), no tool-calling or long-context quality evaluation was run. The engine matches the Hugging Face implementation on 4 golden prompts (bf16-level noise, 31-32 of 32 tokens, `docs/INKLING_SPEC.md` section 15); long-context (16K+) whole-model parity is untested.
- The model thinks by default: the reasoning appears in `content` unless `--reasoning-format` / the template's thinking switch is used.
- Server limits as for Qwen: one sequence at a time (requests queue), `/embeddings` unsupported.

## MTP speculative decoding (exact greedy, V100)
`qv_ink --mtp-depth N --mtp-file inkling2-mini-mtp.qv` and `qv_server --mtp [--mtp-depth N] [--mtp-file PATH]` (temperature-0 requests; default sidecar `<model>-mtp.qv`, else the model stem without the quant suffix + `-mtp.qv`; depth defaults to 3 in the server). Output is identical to plain greedy (ids and logits, `test_ink_mtp`). Speed depends strongly on the text: 0.55x to 1.73x of plain over the measured matrix, about 1.25x on code at short context, and no gain on reasoning-style chat prose through the server (about 2.5 tokens per cycle). Full table, per-stage profile and caveats: docs/INKLING_MTP.md.

## Server defaults added on p31 (2026-11-30)

* `--mtp-max-ctx N` (default 65536, 0 = never): plain decode once the context exceeds N tokens. Tool-call turns under `--mtp-grammar` are exempt. Motivation: MTP was slower than plain at 85K and 258K (docs/LONG_CONTEXT.md); the switch itself is **not yet measured on the server** (pending a GPU window).
* Inkling default sampling temperature is 1.0 (llama.cpp's 0.8 stays for other models); `--temp` or a client value overrides it.
* Literal `<|...|>` special-token text inside Inkling message content is defused (zero-width space), so quoted docs cannot inject control tokens or trigger the "image placeholders" 400.
* Tess-4.5-26B-A3B (Inkling-2-Mini fine-tune; only attention and unembed differ, experts/MTP/vision/tokenizer are byte-identical) converts with `convert_inkling.py --model <Tess dir> --profile q3a5`; the existing mtp/vision sidecars are reused. Quality of the q3a5 Tess file has not been evaluated.

### Measured 2026-11-30 (single runs, V100, int4 KV)

* MTP vs plain decode at a 102K-token prompt (Tess q3a5, 597 generated tokens in both runs): plain 93.2 tok/s (`--mtp-max-ctx 65536`) vs MTP 79.6 tok/s (`--mtp-max-ctx 0`), prefill 1362 tok/s in both.
* Teacher-forced NLL, 2048-token windows at 0 / 8192 / 16384 of one repo text (24.5K tokens; `qv_ink_nll`, nats): Inkling q3a5 0.774 / 0.270 / 0.639, Tess q3a5 0.767 / 0.266 / 0.621. Standard error 0.02-0.04 per window, so single windows are within noise; the sign is the same in all three.

## Small CUDA GPUs

The default CUDA build includes native SM 75 kernels for Turing. To build for
Turing alone, configure with `-DCMAKE_CUDA_ARCHITECTURES=75`.

`QV_INK_WEIGHT_VRAM_MIB` limits the part of the Inkling text checkpoint loaded
into VRAM. The rest stays in pinned host RAM, and CUDA reads it over PCIe. Leave
room for the KV cache, prefill workspaces and the MTP sidecar when setting the
budget. For a 6 GiB card, start with a single slot and compact prefill:

```bash
QV_INK_WEIGHT_VRAM_MIB=2560 QV_VISION_CPU=1 qv_server \
  --model inkling2-mini-q3a5.qv --backend cuda --kv int4 \
  --ctx-size 65536 --parallel 1 --prefill-chunk 64 --port 8000
```

The pinned RAM requirement depends on the checkpoint size. PCIe reads reduce
generation speed compared with keeping all weights in VRAM.

With the 2,560 MiB weight budget, Inkling-2-Mini-Unbound Q4A5 used 4,285 MiB
total device memory on a V100 with the 65,536-token slot, depth-3 MTP and CPU
vision. Short text and image generation both passed. The text smoke test ran at
about 10 tokens/s. This measures the low-memory path on Volta. The Turing binary
was compiled for SM 75 and still needs a hardware run on an RTX 2060.
