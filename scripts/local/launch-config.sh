#!/usr/bin/env bash
# Resolve model geometry once and transport named settings into the container.
# Consumers: env.sh, run-server.sh, and serve.sh. Author: Winston Cai.

resolve_launch_config () {
  case "${REMNANT_INTEGRATION:-v0.5.18}" in
    v0.5.22)
      MODE=${MODE:-baseline}
      case "$MODE" in
        baseline|remnant) ;;
        *) echo "v0.5.22 cache format must be baseline or remnant" >&2; return 2 ;;
      esac ;;
    v0.5.18)
      MODE=${MODE:-native}
      case "$MODE" in
        native|direct) ;;
        *) echo "v0.5.18 serving mode must be native or direct" >&2; return 2 ;;
      esac ;;
    *) echo "Unsupported REMNANT_INTEGRATION=$REMNANT_INTEGRATION" >&2; return 2 ;;
  esac
  CACHE_FORMAT=$MODE
  MODEL_FAMILY=${MODEL_FAMILY:-dsv4}
  case "$MODEL_FAMILY" in
    dsv4) TP=${TP:-4}; MODEL_NAME=${MODEL_NAME:-deepseek-v4-flash} ;;
    dsv41) TP=${TP:-4}; MODEL_NAME=${MODEL_NAME:-deepseek-v4-1-flash}; EP=${EP:-$TP} ;;
    glm53) TP=${TP:-8}; MODEL_NAME=${MODEL_NAME:-glm53-flash}; EP=${EP:-$TP} ;;
    *) echo "MODEL_FAMILY must be dsv4, dsv41 or glm53" >&2; return 2 ;;
  esac
  [[ "$TP" =~ ^[1-9][0-9]*$ ]] || { echo "TP must be a positive integer" >&2; return 2; }
  if [ "$MODEL_FAMILY" = glm53 ] || [ "$MODEL_FAMILY" = dsv41 ]; then
    local family_label=GLM
    [ "$MODEL_FAMILY" != dsv41 ] || family_label=V4.1
    case "$TP" in 1|2|4|8) ;; *) echo "$family_label requires TP1/2/4/8" >&2; return 2 ;; esac
    [[ "$EP" =~ ^[1-9][0-9]*$ ]] && (( EP <= TP && TP % EP == 0 )) || {
      echo "$family_label EP must be a positive divisor of TP (TP=$TP EP=$EP)" >&2; return 2;
    }
  fi
  # A caller's assignment (including scheduler GPU UUIDs) takes precedence.
  GPUS=${GPUS:-${CUDA_VISIBLE_DEVICES:-}}
  if [ -z "$GPUS" ]; then
    GPUS=0
    local index
    for ((index=1; index<TP; index++)); do GPUS+=",$index"; done
  fi
  local -a devices
  IFS=, read -r -a devices <<< "$GPUS"
  if { [ "$MODEL_FAMILY" = glm53 ] || [ "$MODEL_FAMILY" = dsv41 ]; } && {
    (( ${#devices[@]} != TP )) || [[ "$GPUS" == ,* || "$GPUS" == *, || "$GPUS" == *,,* ]];
  }; then
    echo "$family_label needs TP=$TP visible GPUs; got GPUS=$GPUS" >&2; return 2
  fi
}

validate_launch_cache_settings () {
  [ "${REMNANT_INTEGRATION:-v0.5.18}" = v0.5.22 ] || return 0
  if [ "$MODE" = baseline ] && [ -n "${KV_CACHE_KEEP_COUNT:-}${KV_CACHE_LAYER_KEEP_COUNTS:-}" ]; then
    echo "keep settings require remnant" >&2; return 2
  fi
  if [ "$MODE" = remnant ] && [ -n "${HICACHE_RATIO:-}" ]; then
    echo "Remnant does not support HiCache" >&2; return 2
  fi
}

# Keep model and serving settings named across docker exec. Values are separate
# argv elements; spaces and JSON are never interpolated into executable text.
ct_launch_script () {
  local name
  local -a environment=()
  local -a cache_settings
  if [ "$REMNANT_INTEGRATION" = v0.5.22 ]; then
    cache_settings=(KV_CACHE_KEEP_COUNT KV_CACHE_LAYER_KEEP_COUNTS)
  else
    cache_settings=(STORE_IMPLEMENTATION C4_KEEP_COUNT C4_LAYER_KEEP_COUNTS)
  fi
  for name in MODEL_FAMILY MODEL_NAME TP EP GPUS MASTER_PORT MEM_FRAC CTX_LEN \
    MAX_RUN CHUNK MAX_TOTAL_TOKENS GLM_REASONING_PARSER REMNANT_INTEGRATION DECODE_CFG SERVER_SEED REQUEST_METRICS_DIR "${cache_settings[@]}" \
    HICACHE_RATIO NSYS_GRAPH_TRACE DISABLE_FLASHINFER_AUTOTUNE \
    FRONTEND_DIAGNOSTICS DSV4_ASYNC_PREPARATION DSV4_PREPARATION_WORKERS; do
    environment+=(-e "$name=${!name-}")
  done
  docker exec -i "${environment[@]}" "$CONTAINER" bash -s -- "$@"
}
