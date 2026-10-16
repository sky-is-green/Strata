#!/bin/bash
# Chunked imatrix calibration: many short sequences (the whole-sequence path is O(pos)-attention bound
# and touches an ever-growing cold expert set), one process per chunk, each dumping its own imatrix.
# A later merge sums the per-entry sums and ncall (the engine writes sums = sum a^2, ncall = tokens;
# llama-quantize uses sums/ncall, so summation is exact).
set -u
BIN=/home/penis/Desktop/work/strata-nem/build-hip/strata
M="/home/penis/models/nemotron-super/UD-IQ2_XXS/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-UD-IQ2_XXS-00001-of-00003.gguf"
OUT=/tmp/opencode/calib_chunks
CH=${CH:-32}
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
  STRATA_Q36_NEM_RESIDENT=64 STRATA_Q36_NEM_IMATRIX="$OUT/c$c.imatrix" \
    "$BIN" --model "$M" --tokens "$chunk" --n 1 --max-context 256 > "$OUT/c$c.log" 2>&1
  t1=$(date +%s)
  echo "chunk $c: $cnt tokens in $((t1 - t0)) s" | tee -a "$OUT/timing.log"
  i=$((i + CH)); c=$((c + 1))
done
echo "ALL DONE ($c chunks)" | tee -a "$OUT/timing.log"
