#!/bin/bash
# Teacher-forced drift: force K tokens after a P-token prompt so the engine dumps K+1 FULL next-token
# distributions per model (not one), then KL each row against the reference and report the median and the
# flip count.  One token is not a measurement - our own single-token reading said 0.1808 vs 0.1018 in favour
# of the wrong imatrix, and 33 teacher-forced steps reversed it to 0.0569 vs 0.0935.
#
#   ORIG=<reference>.gguf MODELS="tag1:/a.gguf tag2:/b.gguf" ./drift.sh
#
#   ORIG         the reference GGUF (the P of KL(P||Q))                (required)
#   MODELS       space-separated tag:path comparisons                 (required)
#   TOKS_FILE    comma-separated token ids                            (default /tmp/opencode/calib1024.txt)
#   PROMPT_N     prompt tokens                                        (default 32)
#   FORCE_N      teacher-forced tokens, so FORCE_N+1 rows dumped      (default 32)
#   DUMP_VOCAB   the model's vocab, for drift_kl.py                   (default 131072)
#   STRATA_BIN, OUT, TIMEOUT, RES_ENV                                 (see the defaults below)
set -u
BIN=${STRATA_BIN:-"$(dirname "$0")/../../build-hip/strata"}
ORIG=${ORIG:?set ORIG to the reference GGUF}
MODELS=${MODELS:?set MODELS to "tag:path tag:path"}
OUT=${OUT:-/tmp/opencode/drift}
export DUMP_VOCAB=${DUMP_VOCAB:-131072}
mkdir -p "$OUT"
TOKS=$(tr -d '\n' < "${TOKS_FILE:-/tmp/opencode/calib1024.txt}")
IFS=',' read -ra A <<< "$TOKS"
PROMPT=$(IFS=','; echo "${A[*]:0:${PROMPT_N:-32}}")
FORCE=$(IFS=','; echo "${A[*]:${PROMPT_N:-32}:${FORCE_N:-32}}")
run() {   # tag model
  local tag=$1 model=$2 t0
  t0=$(date +%s)
  echo "  [$tag] dumping teacher-forced distributions ..."
  env "${RES_ENV:-STRATA_Q36_NEM_RESIDENT}=64" timeout "${TIMEOUT:-3000}" "$BIN" --model "$model" \
    --tokens "$PROMPT" --force "$FORCE" --max-context 256 --dump-full-logits "$OUT/$tag.f32" \
    > "$OUT/$tag.log" 2>&1
  echo "  [$tag] $(( $(date +%s) - t0 )) s, $(stat -c%s "$OUT/$tag.f32" 2>/dev/null || echo 0) bytes"
}
run orig "$ORIG"
for spec in $MODELS; do run "${spec%%:*}" "${spec#*:}"; done
python3 "$(dirname "$0")/drift_kl.py" "$OUT"
