#!/bin/bash
# Chunked imatrix calibration for a GGUF MoE: many short sequences, one process per chunk, each dumping its
# own imatrix; merge_imatrix.py then sums them (sums and ncall both add, and llama-quantize divides one by
# the other, so summation is exact).  The whole-sequence path is SUPERLINEAR - a 32-token chunk costs ~2 s/token
# where a 128-token run costs ~10 s/token - because the per-row attention is O(pos) and every extra token
# touches more of the cold expert set.  1024 tokens took ~40 min this way vs ~6 h as one sequence.
#
# Why it is portable: llama.cpp's MoE tensor names are standard (ffn_gate_inp / ffn_up_exps / ffn_down_exps,
# see merge_imatrix.py), so the only model-specific part is which engine env var dumps the imatrix - and that
# is what IMX_ENV names.  Calibration on Nemotron 3.5 Super, for the record:
#   MODEL=<super>.gguf TOKS_FILE=<toks> IMX_ENV=STRATA_Q36_NEM_IMATRIX RES_ENV=STRATA_Q36_NEM_RESIDENT \
#     STRATA_BIN=<repo>/build-hip/strata ./calib_chunks.sh
#
#   MODEL       the source GGUF to calibrate on                        (required)
#   TOKS_FILE   comma-separated token ids                             (default /tmp/opencode/calib1024.txt)
#   STRATA_BIN  the engine binary                                     (default ../build-hip/strata)
#   OUT         where the per-chunk dumps + timing.log go             (default /tmp/opencode/calib_chunks)
#   CH          chunk length in tokens                                (default 32)
#   IMX_ENV     env var that makes the engine dump a chunk's imatrix   (default STRATA_Q36_NEM_IMATRIX)
#   RES_ENV     env var that sizes host expert residency              (default STRATA_Q36_NEM_RESIDENT)
set -u
BIN=${STRATA_BIN:-"$(dirname "$0")/../../build-hip/strata"}
M=${MODEL:?set MODEL to the source GGUF to calibrate on}
OUT=${OUT:-/tmp/opencode/calib_chunks}
CH=${CH:-32}
IMX_ENV=${IMX_ENV:-STRATA_Q36_NEM_IMATRIX}
RES_ENV=${RES_ENV:-STRATA_Q36_NEM_RESIDENT}
rm -rf "$OUT"; mkdir -p "$OUT"
TOKS=$(tr -d '\n' < "${TOKS_FILE:-/tmp/opencode/calib1024.txt}")
IFS=',' read -ra A <<< "$TOKS"
N=${#A[@]}
echo "chunked calibration: $N tokens, chunk size $CH, $(( (N + CH - 1) / CH )) processes"
i=0; c=0
while [ $i -lt $N ]; do
  cnt=$CH; [ $((i + CH)) -gt $N ] && cnt=$((N - i))
  chunk=$(IFS=','; echo "${A[*]:$i:$cnt}")
  t0=$(date +%s)
  env "$RES_ENV=64" "$IMX_ENV=$OUT/c$c.imatrix" \
    "$BIN" --model "$M" --tokens "$chunk" --n 1 --max-context 256 > "$OUT/c$c.log" 2>&1
  t1=$(date +%s)
  echo "chunk $c: $cnt tokens in $((t1 - t0)) s" | tee -a "$OUT/timing.log"
  i=$((i + CH)); c=$((c + 1))
done
echo "ALL DONE ($c chunks)" | tee -a "$OUT/timing.log"
