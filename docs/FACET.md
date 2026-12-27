# Facet-Qwen4-35B-A4B on Strata

Facet is the released IQ2/IQ3 quantization of Qwen4-35B-A3B with 12 active
experts per token (A4B) and a full `Q4_0_G128` PLE table. The `strata-facet`
branch adds the `q4_facet` geometry (the `q4_lite` shape with top-12 routing),
per-layer `expert_used_count` lists, the Facet PLE reader, in-file MTP runtime
support and the optional loop adapter.

The model files are the unchanged Hugging Face release:
[SkyIsNotGreen/Facet-Qwen4-35B-A4B](https://huggingface.co/SkyIsNotGreen/Facet-Qwen4-35B-A4B).

## Setup

Requirements: Linux x86-64 with AMD ROCm (`hipconfig`, `rocminfo`), Python
3.10+ with `venv`, CMake, Ninja, curl, and about **40 GB free disk** for the
small point (~45 GB for quality, including the engine build and prepared
files). No prebuilt engine, virtualenv, or model files are required: the first
run creates `.venv`, builds `q4_facet` and the CPU picture reader, and
downloads the weights.

From this branch's checkout on Linux with AMD ROCm:

```bash
git clone -b strata-facet https://github.com/sky-is-green/Strata
cd Strata
./strata-setup                     # small point, 32K context, stock single-pass
./strata-setup --size quality      # 15.00 GB quality body
./strata-setup --loop              # optional T=2 loop adapter (thinking requests)
```

Verified from a clean clone on one RX 7900 XT (gfx1100, ROCm): fresh `.venv`,
from-source `q4_facet` and CPU `strata-vision` builds, Hugging Face downloads
(12.85 GB body + 10.56 GB table + 0.147 GB loop + 0.90 GB mmproj),
preparation, server start with stock and loop T=2 requests, and an image
request (512x512 red square answered `red`). The complete small setup used
about 37 GB of disk including both builds.

`strata-setup` builds `q4_facet` for the detected gfx target and (by default)
the CPU picture reader `strata-vision`, downloads the chosen body, the 10.56 GB
PLE table and the 0.90 GB F16 mmproj, writes the 40-layer trunk view and native
pack, packs the in-file MTP block, writes a run config and starts
`terminal/serve/server.py` on `http://127.0.0.1:8080` (OpenAI and Anthropic
compatible APIs). Re-running it skips finished steps and starts the server
again; `--no-start` prepares only.

Common options: `--context N` (default 32768), `--port N` (default 8080),
`--models-dir DIR` (use files you already downloaded), `--draft-vocab en|cjk`
(default `en`), `--engine PATH` (reuse a `q4_facet` binary), `--no-loop`,
`--vision cpu|off` (default `cpu`), `--vision-tokens N` (default 300).

Vision reads the released `Facet-Qwen4-35B-A4B-mmproj-F16.gguf` through
`strata-vision` on the CPU (no VRAM cost) and is enabled with a bare `--vision`
engine switch plus the config's `"vision"` section (`exe`, `mmproj`, `model`,
`gpu: false`, `max_tokens`). `--vision off` skips the mmproj download and the
reader build. Full Vision150 has not been re-run on Strata; the Vision150
table in the model card remains the
[Loom v1.0.1](https://github.com/sky-is-green/loom-llama.cpp/releases/tag/loom-v1.0.1)
backup measurement.

## Measured on one RX 7900 XT 20 GB (gfx1100, ROCm)

The release Q4 PLE table was used. Speed runs used the fast RDNA3 config
(`STRATA_RDNA23=1`), in-file MTP (`--spec 8`), English draft vocabulary,
`--mmap-experts --ple-io direct --conversation-cache-mib 0`. A CPU-heavy
desktop game was running during timing, so treat single-run differences as
noisy.

| arm | 4K prompt prefill | long-prompt decode | 4-prompt 256-token scan |
|---|---:|---:|---:|
| stock (`loop_passes=1`) | 2258 tok/s (2.0 s) | 176-192 tok/s | 193-242 tok/s (avg ~202) |
| loop T=2 (`loop_passes=2`) | 1631 tok/s (2.6 s) | 110-111 tok/s | 87-149 tok/s (avg ~129) |

For comparison, the model card's Loom v1.0.1 numbers on the same card are
2069 tok/s prompt and 70.3 tok/s decode at 16K f16 KV (and 114.7 tok/s decode
with MTP n=2, 16K, 512 generated tokens), with 78.4 tok/s MTP off. Loom's 12 GB
ship profile also relies on MTP n=2.

Frozen strong-gate AIME-30 screen (first 30 items of
`facet-repo/eval/qwen4-hard-v1/reasoning.jsonl`, 32K cap, xhigh, temperature
1.0, top-p 0.95, top-k 20, sequential, main-thread frozen `grade_math`):

| runtime | correct | caps | mean completion tokens | wall |
|---|---:|---:|---:|---:|
| Loom small (stored reference) | 20/30 | 4 | 11,646 | 109.9 min |
| **Strata stock** (`loop_passes=1`) | **21/30** | 0 | 11,431 | **29.7 min** |
| **Strata loop T=2** (`loop_passes=2`) | **21/30** | 0 | 11,998 | **47.3 min** |

Strata stock vs stored Loom small: 7 item flips (3 Loom-only, 4 Strata-only),
McNemar p=1.0. Strata loop T=2 vs stock: 6 flips (3 each), p=1.0, zero caps in
both. These are temperature-1.0 samples, so item flips include sampling noise;
the consistent difference is wall time, throughput and zero 32K caps. Quality
uses the same `q4_facet` path; the measurements above are for the released
small body.

Useful runtime facts:

- `--mmap-experts` is required on a 30 GB host: without it the default host
  expert arena is about 9 GiB and causes KFD eviction pauses. All 10,240
  experts still fit in VRAM (8.98 GiB cache on the 20 GB card); evictions are
  0 ms.
- `STRATA_RDNA23_EXACT=1` with `STRATA_RDNA23=1` is the exact-parity twin:
  chunk-0 Q4-PLE PPL `4.388510002` and the five fixed greedy probes stay
  byte-identical to the previous exact build. Fast mode changes last-bit
  arithmetic (chunk-0 PPL `4.2825` vs `4.3885`), so do not mix PPL numbers
  across arms. Loop T=2 exact chunk-0 PPL is `4.321772136` (vs
  `4.321772134` before the transposed decode-B layout).
- The MTP block is inside the released body (`blk.40`); `strata-setup` packs
  it with `qwen4_mtp_rt.py --experts native`. `draft_vocab_en.bin` is the
  default draft vocabulary; use `--draft-vocab cjk` for Chinese/Japanese/Korean
  prompts.
- The loop adapter is the upstream 147 MB
  `Qwen4-35B-A3B-Loop.safetensors` (`strata_dual_coda_loop_v1`, core 12..27,
  coda 28..39). With `--loop`, `loop_direct_t1` routes non-thinking requests
  to stock single-pass; thinking requests default to T=2 and can send
  per-request `loop_passes` 1 or 2.
- Vision smoke test (CPU `strata-vision` reader, released F16 mmproj): a
  512x512 red square sent through `/v1/chat/completions` as an `image_url`
  data URL answered `red` (292 prompt tokens, 2 completion tokens).
  `--vision-tokens` controls the per-picture token cap.

## Full model card

The user-facing quickstart and the Loom backup remain in the
[Facet model card](https://huggingface.co/SkyIsNotGreen/Facet-Qwen4-35B-A4B).
