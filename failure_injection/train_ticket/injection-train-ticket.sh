#!/bin/bash
set -euo pipefail

# ============================================================
# TrainTicket fault injection runner for ai-scheduler-machine
# - Targets TrainTicket deployments in namespace train-ticket
# - Supports stress-ng CPU/memory and tc network loss/delay
# - Scales ts-locust-loadgenerator during each run
# - Stores per-run metrics/events/communication under results/
# ============================================================

# -------------------------
# 0. GLOBAL DEFAULTS
# -------------------------
BASE_RESULTS_DIR="results"
DEFAULT_NAMESPACE="train-ticket"
DEFAULT_LOADGEN_DEPLOYMENT="ts-locust-loadgenerator"
DEFAULT_LOADGEN_CONTAINER="locust"
DEFAULT_USERS_PER_REPLICA="100"

# Metric collection scripts expected in the same directory as this script.
RESOURCE_SCRIPT="resources_by_start_end_ns.py"
COMM_SCRIPT_PRIMARY="communication_by_start_end_ns.py"
COMM_SCRIPT_FALLBACK="communication_by_start_end_ipto.py"
EVENT_SCRIPT="events_by_start_end_ns.py"
AGG_SCRIPT="aggregation.py"

mkdir -p "$BASE_RESULTS_DIR"

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "[ERROR] Required command not found: $1" >&2
    exit 1
  fi
}

script_exists_or_warn() {
  local f="$1"
  if [[ ! -f "$f" ]]; then
    echo "[WARN] Script not found in current directory: $f"
    return 1
  fi
  return 0
}

require_cmd kubectl
require_cmd python3
require_cmd date

# Persistent experiment counter: results/experiment_counter.txt
COUNTER_FILE="$BASE_RESULTS_DIR/experiment_counter.txt"
if [[ -f "$COUNTER_FILE" ]]; then
  LAST_ID=$(cat "$COUNTER_FILE")
else
  LAST_ID=0
fi

EXPERIMENT_ID=$((LAST_ID + 1))
echo "$EXPERIMENT_ID" > "$COUNTER_FILE"

echo "[INFO] New experiment id: exp_${EXPERIMENT_ID}"

# -------------------------
# 1. NAMESPACE
# -------------------------
echo
read -p "[?] Namespace [${DEFAULT_NAMESPACE}]: " NAMESPACE_IN
NAMESPACE="${NAMESPACE_IN:-$DEFAULT_NAMESPACE}"

if ! kubectl get namespace "$NAMESPACE" >/dev/null 2>&1; then
  echo "[ERROR] Namespace '$NAMESPACE' does not exist or kubectl cannot access it." >&2
  exit 1
fi

echo "[INFO] Selected namespace: $NAMESPACE"

# -------------------------
# 2. LOAD SETTINGS
# -------------------------
echo
read -p "[?] Loadgenerator deployment [${DEFAULT_LOADGEN_DEPLOYMENT}]: " LOADGEN_DEPLOYMENT_IN
LOADGEN_DEPLOYMENT="${LOADGEN_DEPLOYMENT_IN:-$DEFAULT_LOADGEN_DEPLOYMENT}"

read -p "[?] Loadgenerator container [${DEFAULT_LOADGEN_CONTAINER}]: " LOADGEN_CONTAINER_IN
LOADGEN_CONTAINER="${LOADGEN_CONTAINER_IN:-$DEFAULT_LOADGEN_CONTAINER}"

if ! kubectl -n "$NAMESPACE" get deployment "$LOADGEN_DEPLOYMENT" >/dev/null 2>&1; then
  echo "[ERROR] Loadgenerator deployment '$LOADGEN_DEPLOYMENT' not found in namespace '$NAMESPACE'." >&2
  exit 1
fi

read -p "[?] Users per loadgenerator replica [${DEFAULT_USERS_PER_REPLICA}]: " USERS_IN
USERS="${USERS_IN:-$DEFAULT_USERS_PER_REPLICA}"

echo "[INFO] Users per loadgenerator replica: $USERS"

read -p "[?] Enter load duration in minutes: " LOAD_DURATION_MIN
if [[ -z "$LOAD_DURATION_MIN" || ! "$LOAD_DURATION_MIN" =~ ^[0-9]+$ ]]; then
  echo "[ERROR] Load duration must be an integer number of minutes." >&2
  exit 1
fi
LOAD_DURATION_SEC=$((LOAD_DURATION_MIN * 60))

read -p "[?] Seconds to wait before injecting failure: " WAIT_BEFORE_INJECTION
read -p "[?] Failure duration in seconds: " FAILURE_DURATION
read -p "[?] Loadgenerator replicas (e.g. 1 or 2): " LOADGEN_REPLICAS

for v in WAIT_BEFORE_INJECTION FAILURE_DURATION LOADGEN_REPLICAS; do
  val="${!v}"
  if [[ -z "$val" || ! "$val" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] $v must be an integer." >&2
    exit 1
  fi
done

echo "[INFO] Approx total users ≈ $((USERS * LOADGEN_REPLICAS))"

# Base directory for this experiment:
#   results/<namespace>/exp_<ID>/
EXP_DIR="$BASE_RESULTS_DIR/$NAMESPACE/exp_${EXPERIMENT_ID}"
mkdir -p "$EXP_DIR"
echo "[INFO] Experiment directory: $EXP_DIR"

# -------------------------
# 3. TRAIN-TICKET SERVICE SELECTION
# -------------------------
echo
echo "[INFO] Discovering TrainTicket deployments in namespace '$NAMESPACE'..."
DEPLOYS=()
while IFS= read -r line; do
  [[ -n "$line" ]] && DEPLOYS+=("$line")
done < <(kubectl -n "$NAMESPACE" get deployments.apps -o jsonpath='{range .items[*]}{.metadata.name}{"\n"}{end}' 2>/dev/null | sort || true)

if [[ ${#DEPLOYS[@]} -eq 0 ]]; then
  echo "[ERROR] No deployments found in namespace '$NAMESPACE'. Aborting." >&2
  exit 1
fi

echo "[INFO] Available services/deployments:"
for i in "${!DEPLOYS[@]}"; do
  idx=$((i + 1))
  echo "  $idx) ${DEPLOYS[$i]}"
done

echo
echo "[?] Enter service indices to inject faults into."
echo "    Example: '1 3 5'. Do not select the loadgenerator."
read -ra SVC_IDX

TARGET_DEPLOYS=()
for i in "${SVC_IDX[@]}"; do
  idx=$((i - 1))
  if (( idx < 0 || idx >= ${#DEPLOYS[@]} )); then
    echo "[WARN] Invalid service index: $i (ignored)"
    continue
  fi
  chosen="${DEPLOYS[$idx]}"
  if [[ "$chosen" == "$LOADGEN_DEPLOYMENT" ]]; then
    echo "[WARN] Skipping loadgenerator deployment '$chosen' as a fault target."
    continue
  fi
  TARGET_DEPLOYS+=("$chosen")
done

if [[ ${#TARGET_DEPLOYS[@]} -eq 0 ]]; then
  echo "[ERROR] No valid target services selected." >&2
  exit 1
fi

echo "[INFO] Selected target services: ${TARGET_DEPLOYS[*]}"

# -------------------------
# 4. ANOMALY SELECTION
# -------------------------
AVAILABLE_ANOMALIES=("cpu" "mem" "net_loss" "net_delay")

echo
echo "[INFO] Available anomalies:"
for i in "${!AVAILABLE_ANOMALIES[@]}"; do
  idx=$((i+1))
  echo "  $idx) ${AVAILABLE_ANOMALIES[$i]}"
done

echo
echo "[?] Enter anomaly indices, space separated. Example: '1 4' for cpu + net_delay"
read -ra ANOM_IDX

ANOMALIES=()
for i in "${ANOM_IDX[@]}"; do
  idx=$((i-1))
  if (( idx < 0 || idx >= ${#AVAILABLE_ANOMALIES[@]} )); then
    echo "[WARN] Invalid anomaly index: $i (ignored)"
    continue
  fi
  ANOMALIES+=("${AVAILABLE_ANOMALIES[$idx]}")
done

if [[ ${#ANOMALIES[@]} -eq 0 ]]; then
  echo "[ERROR] No valid anomalies selected." >&2
  exit 1
fi

echo "[INFO] Selected anomalies: ${ANOMALIES[*]}"

# Default anomaly parameters
CPU_CORES=1
MEMORY_BYTES="216M"
NET_LOSS_PERCENT="40"
NET_DELAY="800"     # ms

if [[ " ${ANOMALIES[*]} " == *" cpu "* ]]; then
  read -p "[?] CPU stress cores [${CPU_CORES}]: " CPU_CORES_IN
  CPU_CORES=${CPU_CORES_IN:-$CPU_CORES}
fi

if [[ " ${ANOMALIES[*]} " == *" mem "* ]]; then
  read -p "[?] Memory stress bytes, e.g. 216M [${MEMORY_BYTES}]: " MEM_IN
  MEMORY_BYTES=${MEM_IN:-$MEMORY_BYTES}
fi

if [[ " ${ANOMALIES[*]} " == *" net_loss "* ]]; then
  read -p "[?] Network loss percent [${NET_LOSS_PERCENT}]: " LOSS_IN
  NET_LOSS_PERCENT=${LOSS_IN:-$NET_LOSS_PERCENT}
fi

if [[ " ${ANOMALIES[*]} " == *" net_delay "* ]]; then
  read -p "[?] Network delay in ms [${NET_DELAY}]: " DELAY_IN
  NET_DELAY=${DELAY_IN:-$NET_DELAY}
fi

# -------------------------
# 5. HELPER FUNCTIONS
# -------------------------
get_pod_name() {
  local deploy="$1"
  kubectl -n "$NAMESPACE" get pods \
    -l "app=$deploy" \
    --field-selector=status.phase=Running \
    -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true
}

get_app_container_name() {
  local pod="$1"
  local deploy="$2"

  # Prefer a container with the same name as the deployment.
  if kubectl -n "$NAMESPACE" get pod "$pod" -o jsonpath='{.spec.containers[*].name}' | grep -qw "$deploy"; then
    echo "$deploy"
    return 0
  fi

  # Otherwise return the first non-Istio container.
  kubectl -n "$NAMESPACE" get pod "$pod" \
    -o jsonpath='{range .spec.containers[*]}{.name}{"\n"}{end}' \
    | grep -v '^istio-proxy$' \
    | head -1
}

wait_deployment_ready() {
  local deploy="$1"
  kubectl -n "$NAMESPACE" rollout status deployment/"$deploy" --timeout=300s
}

scale_loadgen() {
  local replicas="$1"
  echo "[INFO] Scaling loadgenerator '$LOADGEN_DEPLOYMENT' to $replicas replica(s)..."
  kubectl -n "$NAMESPACE" scale deployment "$LOADGEN_DEPLOYMENT" --replicas="$replicas"
  kubectl -n "$NAMESPACE" rollout status deployment/"$LOADGEN_DEPLOYMENT" --timeout=300s || true
}

verify_tools() {
  local pod="$1"
  local container="$2"

  echo "[INFO] Verifying tools in $pod/$container..."
  if ! kubectl -n "$NAMESPACE" exec "$pod" -c "$container" -- stress-ng --version >/dev/null 2>&1; then
    echo "[ERROR] stress-ng not found or not executable in $pod/$container." >&2
    return 1
  fi
  if ! kubectl -n "$NAMESPACE" exec "$pod" -c "$container" -- tc -V >/dev/null 2>&1; then
    echo "[ERROR] tc not found or not executable in $pod/$container." >&2
    return 1
  fi
  return 0
}

cleanup_tc() {
  local pod="$1"
  local container="$2"
  kubectl -n "$NAMESPACE" exec "$pod" -c "$container" -- /bin/sh -c \
    'tc qdisc del dev eth0 root 2>/dev/null || true; tc qdisc del dev eth0 root netem 2>/dev/null || true' >/dev/null 2>&1 || true
}

inject_cpu_hog() {
  local pod="$1"
  local container="$2"
  echo "[CPU] Injecting CPU stress on pod $pod/$container: $CPU_CORES core(s) for ${FAILURE_DURATION}s"

  if ! kubectl -n "$NAMESPACE" exec "$pod" -c "$container" -- \
       stress-ng --cpu "$CPU_CORES" --timeout "${FAILURE_DURATION}s" --metrics-brief; then
    echo "[ERROR] CPU injection FAILED on pod $pod" >&2
  else
    echo "[CPU] CPU injection COMPLETED on pod $pod"
  fi
}

inject_mem_leak() {
  local pod="$1"
  local container="$2"
  echo "[MEM] Injecting memory stress on pod $pod/$container: $MEMORY_BYTES for ${FAILURE_DURATION}s"

  if ! kubectl -n "$NAMESPACE" exec "$pod" -c "$container" -- \
       stress-ng --vm 1 --vm-bytes "$MEMORY_BYTES" --vm-hang 0 --timeout "${FAILURE_DURATION}s" --metrics-brief; then
    echo "[ERROR] Memory injection FAILED on pod $pod" >&2
  else
    echo "[MEM] Memory injection COMPLETED on pod $pod"
  fi
}

inject_net_loss() {
  local pod="$1"
  local container="$2"
  echo "[NET_LOSS] Injecting ${NET_LOSS_PERCENT}% loss on pod $pod/$container for ${FAILURE_DURATION}s"

  cleanup_tc "$pod" "$container"
  if ! kubectl -n "$NAMESPACE" exec "$pod" -c "$container" -- /bin/sh -c "
    set -e
    tc qdisc add dev eth0 root netem loss ${NET_LOSS_PERCENT}%
    tc qdisc show dev eth0
    sleep ${FAILURE_DURATION}
    tc qdisc del dev eth0 root || true
  "; then
    echo "[ERROR] Network loss injection FAILED on pod $pod. Check NET_ADMIN capability." >&2
    cleanup_tc "$pod" "$container"
  else
    echo "[NET_LOSS] Network loss injection COMPLETED on pod $pod"
  fi
}

inject_net_delay() {
  local pod="$1"
  local container="$2"
  echo "[NET_DELAY] Injecting ${NET_DELAY}ms delay on pod $pod/$container for ${FAILURE_DURATION}s"

  cleanup_tc "$pod" "$container"
  if ! kubectl -n "$NAMESPACE" exec "$pod" -c "$container" -- /bin/sh -c "
    set -e
    tc qdisc add dev eth0 root netem delay ${NET_DELAY}ms
    tc qdisc show dev eth0
    sleep ${FAILURE_DURATION}
    tc qdisc del dev eth0 root || true
  "; then
    echo "[ERROR] Network delay injection FAILED on pod $pod. Check NET_ADMIN capability." >&2
    cleanup_tc "$pod" "$container"
  else
    echo "[NET_DELAY] Network delay injection COMPLETED on pod $pod"
  fi
}

collect_resource_data() {
  local start_time="$1"
  local end_time="$2"
  local run_dir="$3"

  if script_exists_or_warn "$RESOURCE_SCRIPT"; then
    echo "[INFO] Collecting resource consumption for namespace=$NAMESPACE..."
    python3 "$RESOURCE_SCRIPT" \
      --namespace "$NAMESPACE" \
      --start "$start_time" \
      --end "$end_time" \
      --file_resource "$run_dir/pod_resource_consumption.csv" \
      --file_baro "$run_dir/pod_resource_baro.csv" || echo "[WARN] Resource collection failed."
  fi
}

collect_communication_data() {
  local start_time="$1"
  local end_time="$2"
  local run_dir="$3"

  if [[ -f "$COMM_SCRIPT_PRIMARY" ]]; then
    echo "[INFO] Collecting communication data using $COMM_SCRIPT_PRIMARY..."
    python3 "$COMM_SCRIPT_PRIMARY" \
      --namespace "$NAMESPACE" \
      --start "$start_time" \
      --end "$end_time" \
      --output "$run_dir/pod_communication.csv" || echo "[WARN] Communication collection failed."
  elif [[ -f "$COMM_SCRIPT_FALLBACK" ]]; then
    echo "[INFO] Collecting communication data using $COMM_SCRIPT_FALLBACK..."
    python3 "$COMM_SCRIPT_FALLBACK" \
      --namespace "$NAMESPACE" \
      --start "$start_time" \
      --end "$end_time" \
      --output "$run_dir/pod_communication.csv" || echo "[WARN] Communication collection failed."
  else
    echo "[WARN] No communication collection script found: $COMM_SCRIPT_PRIMARY or $COMM_SCRIPT_FALLBACK"
  fi
}

collect_events_data() {
  local start_time="$1"
  local end_time="$2"
  local run_dir="$3"

  if script_exists_or_warn "$EVENT_SCRIPT"; then
    echo "[INFO] Collecting events for namespace=$NAMESPACE..."
    python3 "$EVENT_SCRIPT" \
      --namespace "$NAMESPACE" \
      --start "$start_time" \
      --end "$end_time" \
      --output "$run_dir/pod_events.csv" || echo "[WARN] Events collection failed."
  fi
}

run_experiment() {
  local ms="$1"
  local anomaly="$2"

  local RUN_TS
  RUN_TS=$(date +"%Y%m%d-%H%M%S")

  local run_dir="$EXP_DIR/$ms/$anomaly/$RUN_TS"
  mkdir -p "$run_dir"

  wait_deployment_ready "$ms" || true

  local pod
  pod=$(get_pod_name "$ms")
  if [[ -z "$pod" ]]; then
    echo "[ERROR] Skipping $ms / $anomaly because no running pod was found." >&2
    return 1
  fi

  local container
  container=$(get_app_container_name "$pod" "$ms")
  if [[ -z "$container" ]]; then
    echo "[ERROR] Could not determine app container for pod $pod." >&2
    return 1
  fi

  local image
  image=$(kubectl -n "$NAMESPACE" get pod "$pod" -o jsonpath="{.spec.containers[?(@.name=='$container')].image}")

  echo
  echo "=============================================="
  echo ">> Service:      $ms"
  echo ">> Target pod:   $pod"
  echo ">> Container:    $container"
  echo ">> Image:        $image"
  echo ">> Anomaly:      $anomaly"
  echo ">> Run dir:      $run_dir"
  echo "=============================================="

  verify_tools "$pod" "$container" || return 1

  local anomaly_params=""
  case "$anomaly" in
    cpu)       anomaly_params="CPU_CORES=$CPU_CORES" ;;
    mem)       anomaly_params="MEMORY_BYTES=$MEMORY_BYTES" ;;
    net_loss)  anomaly_params="NET_LOSS_PERCENT=$NET_LOSS_PERCENT" ;;
    net_delay) anomaly_params="NET_DELAY=${NET_DELAY}ms" ;;
    *)         anomaly_params="UNKNOWN" ;;
  esac

  local start_time injection_time failure_end_time end_time
  start_time=$(date +"%Y-%m-%d %H:%M:%S")

  scale_loadgen "$LOADGEN_REPLICAS"

  echo "[INFO] Keeping load for ${WAIT_BEFORE_INJECTION}s before injecting..."
  sleep "$WAIT_BEFORE_INJECTION"
  injection_time=$(date +"%Y-%m-%d %H:%M:%S")

  echo "[INFO] Injecting anomaly '$anomaly' on pod $pod..."
  case "$anomaly" in
    cpu)       inject_cpu_hog "$pod" "$container" ;;
    mem)       inject_mem_leak "$pod" "$container" ;;
    net_loss)  inject_net_loss "$pod" "$container" ;;
    net_delay) inject_net_delay "$pod" "$container" ;;
    *)         echo "[WARN] Unknown anomaly: $anomaly" ;;
  esac
  failure_end_time=$(date +"%Y-%m-%d %H:%M:%S")

  local remaining=$((LOAD_DURATION_SEC - WAIT_BEFORE_INJECTION - FAILURE_DURATION))
  if (( remaining > 0 )); then
    echo "[INFO] Keeping load for remaining ${remaining}s..."
    sleep "$remaining"
  else
    echo "[WARN] WAIT_BEFORE_INJECTION + FAILURE_DURATION >= LOAD_DURATION_SEC; no extra load time."
  fi

  end_time=$(date +"%Y-%m-%d %H:%M:%S")

  scale_loadgen 1

  local params_file="$run_dir/params.csv"
  local start_epoch end_epoch mid_epoch mid_time
  start_epoch=$(date -d "$start_time" +%s)
  end_epoch=$(date -d "$end_time" +%s)
  mid_epoch=$(( (start_epoch + end_epoch) / 2 ))
  mid_time=$(date -d "@$mid_epoch" +"%Y-%m-%d %H:%M:%S")

  echo "experiment_id,run_ts,start_time,end_time,mid_time,injection_time,failure_end_time,namespace,target_service,target_pod,target_container,target_image,anomaly,users_per_replica,load_duration_mins,wait_before_injection_sec,failure_duration_sec,loadgen_deployment,loadgen_replicas,anomaly_params" > "$params_file"
  echo "\"exp_${EXPERIMENT_ID}\",\"$RUN_TS\",\"$start_time\",\"$end_time\",\"$mid_time\",\"$injection_time\",\"$failure_end_time\",\"$NAMESPACE\",\"$ms\",\"$pod\",\"$container\",\"$image\",\"$anomaly\",$USERS,$LOAD_DURATION_MIN,$WAIT_BEFORE_INJECTION,$FAILURE_DURATION,\"$LOADGEN_DEPLOYMENT\",$LOADGEN_REPLICAS,\"$anomaly_params\"" >> "$params_file"

  collect_resource_data "$start_time" "$end_time" "$run_dir"
  collect_communication_data "$start_time" "$end_time" "$run_dir"
  collect_events_data "$start_time" "$end_time" "$run_dir"
}

# -------------------------
# 6. MAIN LOOP
# -------------------------
EXPERIMENT_START_TIME=$(date +"%Y-%m-%d %H:%M:%S")
echo "[INFO] Experiment start time: $EXPERIMENT_START_TIME"

for ms in "${TARGET_DEPLOYS[@]}"; do
  for anomaly in "${ANOMALIES[@]}"; do
    echo
    echo "===== RUN: service=$ms anomaly=$anomaly ====="
    run_experiment "$ms" "$anomaly" || echo "[WARN] Run failed: service=$ms anomaly=$anomaly"
  done
done

echo
echo "✅ All experiments finished."
echo "📁 Per-run results under: $EXP_DIR/<service>/<anomaly>/<RUN_TS>/"

# -------------------------
# 7. AGGREGATE
# -------------------------
echo
if [[ -f "$AGG_SCRIPT" ]]; then
  echo "[INFO] Aggregating all runs for experiment ID 'exp_${EXPERIMENT_ID}' (dir: $EXP_DIR)..."
  python3 "$AGG_SCRIPT" \
    --results_dir "$EXP_DIR" \
    --batch_id "exp_${EXPERIMENT_ID}" || echo "[WARN] Aggregation failed."
  echo "📁 Aggregated files are in: $EXP_DIR/"
else
  echo "[WARN] Aggregation script not found: $AGG_SCRIPT"
fi

EXPERIMENT_END_TIME=$(date +"%Y-%m-%d %H:%M:%S")
echo "[INFO] Experiment end time: $EXPERIMENT_END_TIME"

EXPERIMENT_META_DIR="$EXP_DIR/experiment"
mkdir -p "$EXPERIMENT_META_DIR"
EXPERIMENT_META_FILE="$EXPERIMENT_META_DIR/experiment_summary.txt"

cat > "$EXPERIMENT_META_FILE" <<EOF_SUMMARY
Experiment ID: exp_${EXPERIMENT_ID}
Namespace: $NAMESPACE

Start time: $EXPERIMENT_START_TIME
End time:   $EXPERIMENT_END_TIME

Target services: ${TARGET_DEPLOYS[*]}
Anomalies:       ${ANOMALIES[*]}

Users per replica:           $USERS
Load duration (minutes):     $LOAD_DURATION_MIN
Wait before injection (s):   $WAIT_BEFORE_INJECTION
Failure duration (s):        $FAILURE_DURATION
Loadgenerator deployment:    $LOADGEN_DEPLOYMENT
Loadgenerator container:     $LOADGEN_CONTAINER
Loadgenerator replicas:      $LOADGEN_REPLICAS
Approx total users:          $((USERS * LOADGEN_REPLICAS))
Results directory:           $EXP_DIR
EOF_SUMMARY

echo "[INFO] Saved experiment metadata to $EXPERIMENT_META_FILE"
