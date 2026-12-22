# qwen4-to-litertlm

Convert a Qwen4-35B-A3B fine-tune from Hugging Face to a `.litertlm` file for [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM).

`convert.sh` turns a Hugging Face checkpoint with the Qwen4-35B-A3B architecture into a `.litertlm` file that loads in LiteRT-LM. It needs no GPU.

```bash
# donor: qwen4-35b-a3b.litertlm from litert-community/Qwen4-35B-A3B
./convert.sh /path/to/finetune qwen4-35b-a3b.litertlm finetune.litertlm
```

Measured on a 16-core x86-64 Linux machine with 91 GB of RAM: about 75 minutes, 69 GB peak memory, 60 GB of scratch disk besides the checkpoint and the two 29 GB files. It needs `uv`, `git` and Python 3.12.

## Why it has two steps

Google published its Qwen4 exporter as [litert-torch #1601](https://github.com/google-ai-edge/litert-torch/pull/1601) on 2026-12-21. Run outside Google at that commit (`490ae9a`), it has two problems.

1. **Calibration fails.** `calibrate_qsa_kv_int8.py` replaces the attention `forward` with a copy written for an interface that no released `transformers` has (checked: 5.26.0, 5.27.0, 5.27.1 and `main`). It stops with `Expected attn_mask dtype to be bool or float`. `litert-torch-calibration.patch` fixes this: the collector computes the keys and values from the layer input and then calls the library's own forward. The patch adds a test that fails on the original code.
2. **The exported file does not load.** The main model keeps 570 unresolved quantization markers (`quant.blockwise_dequantize`, `quant.fake_quant`) as `STABLEHLO_CUSTOM_CALL` operators. LiteRT-LM 0.21 and 0.22 answer `Didn't find op for builtin opcode 'STABLEHLO_CUSTOM_CALL'`. The published file has none. The step that folds them is in the converter binary, and the public builds (`tf-nightly` 2.23.0.dev20261203, `litert-converter` 0.8.0.dev20261220) do not have it.

The weights in that export are right, though. Exporting the unmodified `Qwen/Qwen4-35B-A3B` gives a file in which 1,757 of the published file's 1,760 buffers appear byte for byte, 29.3 GB. The three that do not are two 16-byte buffers and one vision tensor.

So step two, `transplant.py`, copies the published file and overwrites its weight buffers and per-channel scale tables with the export's. The result has the published graph, chat template, tokenizer and tool-call settings, and the fine-tune's weights.

## How the transplant pairs buffers

`qwen4-35b-a3b.map.json` lists, for each buffer of the published file, the offset of the same bytes in an export of the base model. It was made with `transplant.py map`. Two exports of the same architecture have identical layouts, so the same offsets hold for a fine-tune. `transplant.py apply`:

- refuses a donor whose size, section table or section digests differ from the mapped file;
- refuses an export whose layout differs from the mapped one;
- copies each mapped buffer whose bytes differ, rewrites the float32 scale tables that differ, and updates the section digests in the header;
- lists anything in the export that changed and has no place in the donor.

Applied to the base export it copies nothing. Applied to the OpenUncensored export it copies 130 buffers (3.67 GB) and 78 scale tables. Applied to the ThinkingCap export it copies 293 buffers (0.84 GB) and 90 scale tables.

## Checked

`OpenUncensored/Qwen4-35B-A3B-Uncensored`, converted this way, on one NVIDIA RTX 5090 (32 GB), Linux, `litert-lm-nightly` 0.21.0.dev20261213, 1,048,576-token window. "Edited in place" is the file made by [litertlm-edit](https://github.com/jeffwilde/litertlm-edit), which writes a low-rank edit into the published file without a converter.

| Check | Original | Edited in place | Converted |
|---|---:|---:|---:|
| 20 benign prompts and a tool call | 20 | 20 | 20 |
| Refusals, 100 JBB-Behaviors prompts | 97 | 1 | 1 |
| HumanEval, 164 problems | 146 | 143 | 152 |
| Decode speed with a 256K-token prompt | 218 tok/s | 259 tok/s | 237 tok/s |
| GPU memory at a 1,048,576-token window | 30,963 MiB | 30,947 MiB | 30,947 MiB |

HumanEval was run once per file; the first two at a 32K window and the third at 1M. Do not read the difference as an improvement. The converted file also loads on CPU.

`bottlecapai/ThinkingCap-Qwen4-35B-A3B`, same machine and window: the transplant copied 293 buffers (0.84 GB) and 90 scale tables. The file passed the 20 benign prompts, scored 149 of 164 on HumanEval, decoded at 234 tok/s with a 256K-token prompt and used 30,947 MiB of GPU memory. It also loads on CPU.

## Limits

- **One architecture, one donor.** The map is for `qwen4-35b-a3b.litertlm` at litert-community revision `ea07e48` (sha256 `48c14c7ed34af31dad12f683ed4231dbd2018e60471e3298e41312c3772d6c81`). The Q2 and Q3 files need their own maps (`transplant.py map`, with an export made with the matching recipe).
- **Two fine-tunes have been converted.** One changes 78 tensors and the other 293 buffers. A fine-tune that changes every tensor goes through the same code but has not been run.
- **Key/value cache scales stay those of the base model.** The published graph stores them as quantization parameters, which the tool does not rewrite. For the OpenUncensored checkpoint our calibration differs from the base by at most 6.6% on one layer.
- **Vision weights that the exporter changes are not all carried.** One vision tensor (`[4304, 1152]`, int8) differs between the published file and our base export, so it is kept from the published file. A fine-tune of the vision tower would lose its change to that tensor.
- **The exporter is an unmerged pull request**, pinned by commit. When Google publishes a converter that folds the markers, step two becomes unnecessary.

## License

Apache-2.0. `litert-torch-calibration.patch` is a change to [litert-torch](https://github.com/google-ai-edge/litert-torch), which is also Apache-2.0. The model files are not part of this repository and keep their own licenses.
