#!/bin/bash
# A trustworthy drift: teacher-force K tokens after a P-token prompt so the engine dumps K+1 full
# next-token distributions (not one), for the original and each re-quant, then KL each row.
set -u
cd /home/penis/Desktop/work/strata-nem
BIN=./build-hip/strata
ORIG="/home/penis/models/nemotron-super/UD-IQ2_XXS/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-UD-IQ2_XXS-00001-of-00003.gguf"
EXP=/home/penis/models/nemotron-super-exp
OUT=/tmp/opencode/drift
mkdir -p "$OUT"
TOKS=$(tr -d '\n' < /tmp/opencode/calib1024.txt)
IFS=',' read -ra A <<< "$TOKS"
PROMPT=$(IFS=','; echo "${A[*]:0:32}")
FORCE=$(IFS=','; echo "${A[*]:32:32}")
run() {  # tag model
  local tag=$1 model=$2
  local t0=$(date +%s)
  echo "  [$tag] dumping 33 teacher-forced distributions ..."
  STRATA_Q36_NEM_RESIDENT=64 timeout 3000 "$BIN" --model "$model" --tokens "$PROMPT" --force "$FORCE" \
    --max-context 256 --dump-full-logits "$OUT/$tag.f32" > "$OUT/$tag.log" 2>&1
  echo "  [$tag] $(( $(date +%s) - t0 )) s, $(stat -c%s "$OUT/$tag.f32" 2>/dev/null || echo 0) bytes"
}
run orig "$ORIG"
run imx128 "$EXP/super-exp-iq1m-q2_0-imx.gguf"
run imx1024 "$EXP/super-exp-iq1m-q2_0-imx1024.gguf"
python3 /tmp/opencode/drift_kl.py
