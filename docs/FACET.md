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
`--vision cpu|off` (default `cpu`), `--vision-tokens N` (default 300),
`--expert-cache N|auto` (resident experts in VRAM; default `auto`; `5376` is
the measured 12 GB-card profile below).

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

### 12 GB VRAM profile

`./strata-setup --expert-cache 5376` (or add `--expert-cache 5376` to the run
config in place of `auto`) fits the release small point on a 12 GB card with
the default 32K context and int8 KV. Experts outside the cache are computed by
the CPU miss pool from the `--mmap-experts` mapping; the PLE table stays on
host/SSD.

Measured on the 20 GB RX 7900 XT by capping the cache with the same engine and
config (used = 20480 MiB minus the engine's "VRAM free with everything loaded"):

| `--expert-cache` | cache GiB | VRAM used | 4K prompt prefill | long-prompt decode |
|---:|---:|---:|---:|---:|
| 10240 (`auto`, 20 GB card) | 8.98 | 15020 MiB (14.7 GiB) | 2258 tok/s | 176-192 tok/s |
| 6144 | 5.39 | 11340 MiB (11.07 GiB) | 1792 tok/s | 91.6 tok/s |
| **5376 (12 GB profile)** | **4.72** | **10650 MiB (10.40 GiB)** | **1835 tok/s** | **92.6 tok/s** |
| 4608 | 4.04 | 9960 MiB (9.73 GiB) | 1808 tok/s | 89.6 tok/s |

- 5376 slots leaves about 1.6 GiB headroom on a 12 GiB card at the default
  32K int8 KV; 6144 slots peaks at ~11.1 GiB and leaves ~0.9 GiB.
- The CPU miss pool runs 8 workers at 52.5% resident experts; the 4K prompt
  prefill keeps its CPU share (chunks up to 3072 tokens).
- Long-prompt decode is one 46-token completion after a 4,194-token prompt;
  host VmHWM during a 16K-context request is ~11.3 GiB with `--mmap-experts`.

For comparison, the model card's Loom v1.0.1 numbers on the same card are
2069 tok/s prompt and 70.3 tok/s decode at 16K f16 KV (and 114.7 tok/s decode
with MTP n=2, 16K, 512 generated tokens), with 78.4 tok/s MTP off. The 12 GB
profile above replaces the earlier Loom 12 GB profile on Strata.

Frozen strong-gate AIME-30 screen (first 30 items of
`facet-repo/eval/qwen4-hard-v1/reasoning.jsonl`, 32K cap, xhigh, temperature
1.0, top-p 0.95, top-k 20, sequential, main-thread frozen `grade_math`):

| runtime | correct | caps | mean completion tokens | wall |
|---|---:|---:|---:|---:|
| Loom small (stored reference) | 20/30 | 4 | 11,646 | 109.9 min |
| **Strata stock** (`loop_passes=1`) | **21/30** | 0 | 11,431 | **29.7 min** |
| **Strata loop T=2** (`loop_passes=2`) | **21/30** | 0 | 11,998 | **47.3 min** |
| **Strata D3 quality, stock** | **23/30** | 0 | 10,187 | **27.3 min** |

Strata stock vs stored Loom small: 7 item flips (3 Loom-only, 4 Strata-only),
McNemar p=1.0. Strata loop T=2 vs stock: 6 flips (3 each), p=1.0, zero caps in
both. These are temperature-1.0 samples, so item flips include sampling noise;
the consistent difference is wall time, throughput and zero 32K caps. D3 is
the quality point (2026-12-29; `Facet-Qwen4-35B-A4B-quality-IQ2_S-IQ3_S-IQ3_XXS.gguf`)
and ran the full strong gate through the same `q4_facet` path: AIME-30 23/30
(0 caps, 27.3 min), MATH-500-100 98/100, GPQA-198 176/198, reasoning100
86/100, IFEval 448/467 effective, Vision150 137/150, PPL test 7.3003; see
facet-repo `docs/strong-gate.md`. The rows above are otherwise the small body.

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

## Context scaling (2026-12-28)

One RX 7900 XT 20 GB, one request per point, prompt at ~85% of the context
(WikiText-2 train text), 16 generated tokens, temperature 0, fast RDNA3 mode,
in-file MTP `--spec 8`, English draft vocabulary, `--mmap-experts --ple-io
direct --conversation-cache-mib 0 --kv-grow`, run with `--max-context 1048576`
and `STRATA_KV_AUTO_RESIDENT=0` (K/V grows in VRAM; the expert cache gives
slots back as context grows; no host K/V streaming). The 1M point uses
`--kv q4_0`; the smaller points use `--kv int8`.

| ctx | KV | prompt tokens | prefill tok/s | decode tok/s | resident experts | VRAM used |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 16K | int8 | 13,949 | 2,698 (5.2 s) | 90.3 | 10,240 | ~16.6 GiB |
| 64K | int8 | 55,728 | 2,864 (19.5 s) | 91.2 | 9,570 | ~16.6 GiB |
| 128K | int8 | 111,434 | 2,944 (37.9 s) | 66.0 | 8,635 | ~16.6 GiB |
| 256K | int8 | 222,845 | 2,645 (84.3 s) | 48.0 | 6,698 | ~16.6 GiB |
| 512K | int8 | 445,667 | 2,437 (182.9 s) | 49.9 | 2,958 | ~16.6 GiB |
| 1M | q4_0 | 891,312 | 1,635 (545.3 s) | 39.0 | 2,223 | ~16.5 GiB |

- Prefill is 2.4-2.9k tok/s through 512K and 1,635 tok/s at 1M; decode with 16
  generated tokens falls from ~90 tok/s at 16-64K to ~50 at 256-512K and 39.0
  at 1M as QSA/indexer work grows and fewer experts stay cached.
- VRAM used stays ~16.5 GiB (3.5 GiB free on the 20 GB card): `--kv-grow`
  remaps expert-cache slots into K/V (10,240 -> 2,958 at 512K int8 -> 2,223 at
  1M q4_0) instead of adding VRAM. Host VmHWM peaks ~11.9 GiB.
- Without `--kv-grow`, the engine's auto K/V spill chooses host K/V streaming
  (65,536 VRAM cells plus host pinned K/V); that configuration was not used
  for the table above.
- Artifacts: `bench/ctx-int8.json`, `bench/ctx-q4-1m.json`,
  `server-ctx-int8.log`, `server-ctx-q4.log`.

## Serving concurrency (2026-12-28)

`--batch 4 --prompt-cache 0` on the fast-en-spec8 config (loop adapter off;
`--batch` does not take the loop adapter yet), int8 KV, 32K max context, all
10,240 experts cached (the four slot sessions take 1.69 GiB; 4216 MiB free
VRAM with everything loaded). Streaming client, unique WikiText-2 prompts at
80% of the per-slot context, 128 output tokens, temperature 0:

| per-slot ctx | concurrency | median TTFT | span | steady decode/request | aggregate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16K | 1 | 5.4 s | 6.3 s | 152 tok/s | 152 tok/s |
| 16K | 2 | 10.2 s | 16.6 s | 78 tok/s (73-83) | 146 tok/s |
| 16K | 4 | 18.5 s | 29.5 s | 56 tok/s (49-65) | 196 tok/s |
| 32K | 1 | 10.4 s | 11.2 s | — | — |
| 32K | 2 | 18.2 s | 29.0 s | — | — |
| 32K | 4 | 33.4 s | 49.8 s | — | — |

- TTFT grows roughly linearly with concurrency (serialized prompt reads; the
  16K prompt is ~13.1k tokens, the 32K prompt ~26.2k tokens).
- Decode pauses while another slot's prompt is being read; the steady
  decode/request and aggregate figures are from a short 72-token-prompt test
  with all slots active (128 tokens each: 152.2 tok/s at 1, 77.8 at 2,
  55.7 at 4). Long-prompt per-request server averages include those pauses
  (9-23 tok/s for paused requests, 95-97 tok/s for the last clean one).
- Artifacts: `bench/stream16.json`, `bench/stream32.json`, `bench/conc16.json`,
  `bench/conc32.json`, `bench/conc-short.json`, `server-stream*.log`.

## Full model card

The user-facing quickstart and the Loom backup remain in the
[Facet model card](https://huggingface.co/SkyIsNotGreen/Facet-Qwen4-35B-A4B).
