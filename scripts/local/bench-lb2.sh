#!/usr/bin/env bash
# =====================================================================
# bench-lb2.sh <tag> [port] [out_dir]
#   Official LongBench v2 evaluation against an ALREADY-RUNNING SGLang server
#   (bring it up with serve.sh). The official lm-eval task is a
#   multiple-choice/log-likelihood task, so use SGLang's /v1/completions API
#   through lm-eval's local-completions backend.
#
#   tag     = results label (e.g. baseline-0731, remnant-0731)
#   MODEL_PATH must point to the server checkpoint tokenizer on this host.
#   Author: Winston Cai.
#   port    = server port, default $PORT (from env.sh)
#   out_dir = lm-eval output directory (default
#             <RESULTS_HOST>/lb2/<tag>/<ts>)
#
# Resumability is provided by lm-eval's SQLite request cache. Re-run with the
# same output directory and --use_cache prefix to reuse completed requests.
# =====================================================================
set -u
. "$(dirname "$0")/env.sh"

TAG=${1:-} PORT=${2:-$PORT} OUT=${3:-}
[ -n "$TAG" ] || { echo "usage: $0 <tag> [port] [out_dir]"; exit 1; }
# An in-image client inherits its launching worker's verified fork identities.
case "${BENCH_EXECUTION:-docker}" in
  docker) check_sources || exit 1 ;;
  direct) ;;
  *) echo "BENCH_EXECUTION must be docker or direct" >&2; exit 2 ;;
esac

LM_EVAL_BIN=${LM_EVAL_BIN:-lm-eval}
command -v "$LM_EVAL_BIN" >/dev/null 2>&1 \
  || { echo "FATAL: '$LM_EVAL_BIN' not found; install lm-eval[api,longbench]==0.4.13" >&2; exit 1; }

curl -fsS -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 \
  || { echo "FATAL: no server on 127.0.0.1:$PORT (run serve.sh first)"; exit 1; }

if [ -z "$OUT" ]; then
  OUT="$RESULTS_HOST/lb2/$TAG/$(ts)"
fi
mkdir -p "$OUT" || exit 1

BASE_URL="http://127.0.0.1:$PORT/v1/completions"
probe_status=$(curl -sS -m 5 -o /dev/null -w '%{http_code}' \
  -X POST "$BASE_URL" \
  -H 'Content-Type: application/json' \
  --data "{\"model\":\"$MODEL_NAME\",\"prompt\":\"\",\"max_tokens\":0}" \
  2>/dev/null || true)
case "$probe_status" in
  200|400|422) ;;
  *)
    echo "FATAL: SGLang completions endpoint unavailable at $BASE_URL (HTTP ${probe_status:-no-response})" >&2
    exit 1
    ;;
esac

# lm-eval otherwise truncates long examples to its default 2,048 tokens.
curl -fsS -m 30 "http://127.0.0.1:$PORT/server_info" > "$OUT/server-info.json" || exit 1
context_length=$(python3 - "$OUT/server-info.json" "$MODEL_NAME" <<'PY_INFO'
import json
import sys
from pathlib import Path

info = json.loads(Path(sys.argv[1]).read_text())
if info.get("served_model_name") != sys.argv[2]:
    raise SystemExit(f"Expected model {sys.argv[2]!r}, server is serving {info.get('served_model_name')!r}")
length = info.get("context_length")
if type(length) is not int or length < 2:
    raise SystemExit(f"Invalid server context_length: {length!r}")
print(length)
PY_INFO
) || exit 1

CACHE_PREFIX="$OUT/lm-eval-cache"

echo "== LongBench v2 official: tag=$TAG server=127.0.0.1:$PORT -> $OUT =="
"$LM_EVAL_BIN" run \
  --model local-completions \
  --model_args "model=$MODEL_NAME,base_url=$BASE_URL,tokenizer_backend=huggingface,tokenizer=$MODEL_PATH,trust_remote_code=True,max_length=$context_length,num_concurrent=1,max_retries=3" \
  --tasks longbench2 \
  --batch_size 1 \
  --seed 0 \
  --output_path "$OUT" \
  --log_samples \
  --use_cache "$CACHE_PREFIX"
RC=$?
echo "[lb2] official lm-eval artifacts at $OUT"
exit "$RC"
