#!/bin/bash
set -euo pipefail

# ========================================
# 0. GLOBAL SETUP
# ========================================

BASE_RESULTS_DIR="results"
mkdir -p "$BASE_RESULTS_DIR"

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

# ========================================
# 1. NAMESPACE SELECTION (MENU + FALLBACK)
# ========================================

echo
echo "[INFO] Fetching namespaces..."
NS_LIST=()

# Try to list namespaces; if forbidden or fails, we'll fall back to manual input
if NS_OUTPUT=$(kubectl get namespaces -o jsonpath='{range .items[*]}{.metadata.name}{"\n"}{end}' 2>/dev/null); then
  while IFS= read -r line; do
    [[ -n "$line" ]] && NS_LIST+=("$line")
  done <<< "$NS_OUTPUT"
fi

if [[ ${#NS_LIST[@]} -eq 0 ]]; then
  echo "[WARN] Could not list namespaces (no permission or none found)."
  read -p "[?] Enter namespace manually (e.g. online-boutique, ipto-uc1, upm): " NAMESPACE
  if [[ -z "$NAMESPACE" ]]; then
    echo "[ERROR] Empty namespace. Aborting."
    exit 1
  fi
else
  echo "[INFO] Available namespaces:"
  for i in "${!NS_LIST[@]}"; do
    idx=$((i+1))
    echo "  $idx) ${NS_LIST[$i]}"
  done

  echo
  read -p "[?] Choose namespace index: " NS_IDX_RAW
  NS_IDX=$((NS_IDX_RAW-1))

  if (( NS_IDX < 0 || NS_IDX >= ${#NS_LIST[@]} )); then
    echo "[ERROR] Invalid namespace index: $NS_IDX_RAW"
    exit 1
  fi

  NAMESPACE="${NS_LIST[$NS_IDX]}"
fi

echo "[INFO] Selected namespace: $NAMESPACE"

# ========================================
# 2. LOAD SETTINGS
# ========================================

echo
# Users per replica is fixed to 100 (as in the original script)
USERS=100
echo "[INFO] Users per loadgenerator replica fixed to $USERS"

read -p "[?] Enter load duration in minutes: " LOAD_DURATION_MIN
LOAD_DURATION_SEC=$((LOAD_DURATION_MIN * 60))

read -p "[?] Seconds to wait before injecting failure: " WAIT_BEFORE_INJECTION
read -p "[?] Failure duration in seconds: " FAILURE_DURATION
read -p "[?] Loadgenerator replicas (e.g. 1 or 2): " LOADGEN_REPLICAS
echo "[INFO] Approx total users ≈ $((USERS * LOADGEN_REPLICAS))"

# Base directory for this experiment:
#   results/<namespace>/exp_<ID>/
EXP_DIR="$BASE_RESULTS_DIR/$NAMESPACE/exp_${EXPERIMENT_ID}"
mkdir -p "$EXP_DIR"
echo "[INFO] Experiment directory: $EXP_DIR"

# ========================================
# 3. SERVICE (MICROSERVICE) SELECTION BY NUMBER
# ========================================

echo
echo "[INFO] Discovering Deployments in namespace '$NAMESPACE'..."
DEPLOYS=()
while IFS= read -r line; do
  [[ -n "$line" ]] && DEPLOYS+=("$line")
done < <(kubectl -n "$NAMESPACE" get deployments.apps -o jsonpath='{range .items[*]}{.metadata.name}{"\n"}{end}' 2>/dev/null || true)

if [[ ${#DEPLOYS[@]} -eq 0 ]]; then
  echo "[ERROR] No deployments found in namespace '$NAMESPACE'. Aborting."
  exit 1
fi

echo "[INFO] Available services (deployments):"
for i in "${!DEPLOYS[@]}"; do
  idx=$((i + 1))
  echo "  $idx) ${DEPLOYS[$i]}"
done

echo
echo "[?] Enter service indices (space separated, e.g. '1 3 5'):"
read -ra SVC_IDX

PODS=()
for i in "${SVC_IDX[@]}"; do
  idx=$((i - 1))
  if (( idx < 0 || idx >= ${#DEPLOYS[@]} )); then
    echo "[WARN] Invalid service index: $i (ignored)"
    continue
  fi
  PODS+=("${DEPLOYS[$idx]}")
done

if [[ ${#PODS[@]} -eq 0 ]]; then
  echo "[ERROR] No valid services selected."
  exit 1
fi

echo "[INFO] Selected target services: ${PODS[*]}"

# ========================================
# 4. ANOMALY SELECTION BY NUMBER
# ========================================

AVAILABLE_ANOMALIES=("cpu" "mem" "net_loss" "net_delay")

echo
echo "[INFO] Available anomalies:"
for i in "${!AVAILABLE_ANOMALIES[@]}"; do
  idx=$((i+1))
  echo "  $idx) ${AVAILABLE_ANOMALIES[$i]}"
done

echo
echo "[?] Enter anomaly indices (space separated, e.g. '1 4' for cpu + net_delay):"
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
  echo "[ERROR] No valid anomalies selected."
  exit 1
fi

echo "[INFO] Selected anomalies: ${ANOMALIES[*]}"

# Default anomaly parameters
CPU_CORES=2
MEMORY_BYTES="216M"
NET_LOSS_PERCENT="40"
NET_DELAY="800"     # ms

# Ask only for parameters of the anomalies actually chosen
if [[ " ${ANOMALIES[*]} " == *" cpu "* ]]; then
  read -p "[?] CPU hog cores (default 2): " CPU_CORES_IN
  CPU_CORES=${CPU_CORES_IN:-$CPU_CORES}
fi

if [[ " ${ANOMALIES[*]} " == *" mem "* ]]; then
  read -p "[?] Memory leak bytes (e.g. 216M, default 216M): " MEM_IN
  MEMORY_BYTES=${MEM_IN:-$MEMORY_BYTES}
fi

if [[ " ${ANOMALIES[*]} " == *" net_loss "* ]]; then
  read -p "[?] Network loss percent (default 40): " LOSS_IN
  NET_LOSS_PERCENT=${LOSS_IN:-$NET_LOSS_PERCENT}
fi

if [[ " ${ANOMALIES[*]} " == *" net_delay "* ]]; then
  read -p "[?] Network delay in ms (default 800): " DELAY_IN
  NET_DELAY=${DELAY_IN:-$NET_DELAY}
fi

# ========================================
# 5. HELPER FUNCTIONS
# ========================================

get_pod_name() {
  local deploy="$1"
  kubectl -n "$NAMESPACE" get pods \
    -l "app=$deploy" \
    -o jsonpath='{.items[0].metadata.name}' 2>/dev/null
}

scale_loadgen() {
  local replicas="$1"
  echo "[INFO] Scaling loadgenerator to $replicas replica(s)..."
  kubectl -n "$NAMESPACE" scale deployment loadgenerator --replicas="$replicas"
}

inject_cpu_hog() {
  local pod="$1"
  echo "[CPU] Injecting CPU hog on pod $pod: $CPU_CORES cores for ${FAILURE_DURATION}s"

  if ! kubectl -n "$NAMESPACE" exec "$pod" -- \
       stress-ng --cpu "$CPU_CORES" --timeout "${FAILURE_DURATION}s"; then
    echo "[ERROR] CPU hog injection FAILED on pod $pod" >&2
  else
    echo "[CPU] CPU hog injection COMPLETED on pod $pod"
  fi
}

inject_mem_leak() {
  local pod="$1"
  echo "[MEM] Injecting memory leak on pod $pod: $MEMORY_BYTES for ${FAILURE_DURATION}s"

  if ! kubectl -n "$NAMESPACE" exec "$pod" -- \
       stress-ng --vm 1 --vm-bytes "$MEMORY_BYTES" --vm-hang 0 --timeout "${FAILURE_DURATION}s"; then
    echo "[ERROR] Memory leak injection FAILED on pod $pod" >&2
  else
    echo "[MEM] Memory leak injection COMPLETED on pod $pod"
  fi
}

inject_net_loss() {
  local pod="$1"
  echo "[NET_LOSS] Injecting ${NET_LOSS_PERCENT}% loss on pod $pod for ${FAILURE_DURATION}s"

  if ! kubectl -n "$NAMESPACE" exec "$pod" -- /bin/sh -c "
    set -e
    tc qdisc add dev eth0 root netem loss ${NET_LOSS_PERCENT}% 2>/dev/null || \
    tc qdisc replace dev eth0 root netem loss ${NET_LOSS_PERCENT}%
    sleep ${FAILURE_DURATION}
    tc qdisc del dev eth0 root netem 2>/dev/null || true
  "; then
    echo "[ERROR] Network loss injection FAILED on pod $pod" >&2
  else
    echo "[NET_LOSS] Network loss injection COMPLETED on pod $pod"
  fi
}

inject_net_delay() {
  local pod="$1"
  echo "[NET_DELAY] Injecting ${NET_DELAY}ms delay on pod $pod for ${FAILURE_DURATION}s"

  if ! kubectl -n "$NAMESPACE" exec "$pod" -- /bin/sh -c "
    set -e
    tc qdisc add dev eth0 root netem delay ${NET_DELAY}ms 2>/dev/null || \
    tc qdisc replace dev eth0 root netem delay ${NET_DELAY}ms
    sleep ${FAILURE_DURATION}
    tc qdisc del dev eth0 root netem 2>/dev/null || true
  "; then
    echo "[ERROR] Network delay injection FAILED on pod $pod" >&2
  else
    echo "[NET_DELAY] Network delay injection COMPLETED on pod $pod"
  fi
}

run_experiment() {
  local ms="$1"
  local anomaly="$2"

  # Per-run timestamp (so runs don't overwrite each other)
  local RUN_TS
  RUN_TS=$(date +"%Y%m%d-%H%M%S")

  # results/<ns>/exp_<ID>/<service>/<anomaly>/<RUN_TS>/
  local run_dir="$EXP_DIR/$ms/$anomaly/$RUN_TS"
  mkdir -p "$run_dir"

  local pod
  pod=$(get_pod_name "$ms" || true)
  if [[ -z "$pod" ]]; then
    echo "[ERROR] Skipping $ms / $anomaly because we couldn't find a pod." >&2
    return 1
  fi

  echo
  echo "=============================================="
  echo ">> Service:      $ms"
  echo ">> Target pod:   $pod"
  echo ">> Anomaly:      $anomaly"
  echo ">> Run dir:      $run_dir"
  echo "=============================================="

  local anomaly_params=""
  case "$anomaly" in
    cpu)       anomaly_params="CPU_CORES=$CPU_CORES" ;;
    mem)       anomaly_params="MEMORY_BYTES=$MEMORY_BYTES" ;;
    net_loss)  anomaly_params="NET_LOSS_PERCENT=$NET_LOSS_PERCENT" ;;
    net_delay) anomaly_params="NET_DELAY=${NET_DELAY}ms" ;;
    *)         anomaly_params="UNKNOWN" ;;
  esac

  # ========================================
  # RUN: LOAD + ANOMALY
  # ========================================

  local start_time
  start_time=$(date +"%Y-%m-%d %H:%M:%S")

  # Scale loadgen up
  scale_loadgen "$LOADGEN_REPLICAS"

  echo "[INFO] Keeping load for ${WAIT_BEFORE_INJECTION}s before injecting..."
  sleep "$WAIT_BEFORE_INJECTION"
  injection_time=$(date +"%Y-%m-%d %H:%M:%S")
  
  echo "[INFO] Injecting anomaly '$anomaly' on pod $pod..."
  case "$anomaly" in
    cpu)       inject_cpu_hog "$pod" ;;
    mem)       inject_mem_leak "$pod" ;;
    net_loss)  inject_net_loss "$pod" ;;
    net_delay) inject_net_delay "$pod" ;;
    *)
      echo "[WARN] Unknown anomaly: $anomaly (no injection performed)"
      ;;
  esac
  failure_end_time=$(date +"%Y-%m-%d %H:%M:%S")
  local remaining=$((LOAD_DURATION_SEC - WAIT_BEFORE_INJECTION - FAILURE_DURATION))
  if (( remaining > 0 )); then
    echo "[INFO] Keeping load for remaining ${remaining}s..."
    sleep "$remaining"
  else
    echo "[WARN] WAIT_BEFORE_INJECTION + FAILURE_DURATION >= LOAD_DURATION_SEC; no extra load time."
  fi

  local end_time
  end_time=$(date +"%Y-%m-%d %H:%M:%S")

  scale_loadgen 1

  # ---- params.csv for this run ----
  local params_file="$run_dir/params.csv"

  local start_epoch end_epoch mid_epoch mid_time
  start_epoch=$(date -d "$start_time" +%s)
  end_epoch=$(date -d "$end_time" +%s)
  mid_epoch=$(( (start_epoch + end_epoch) / 2 ))
  mid_time=$(date -d "@$mid_epoch" +"%Y-%m-%d %H:%M:%S")

  echo "experiment_id,run_ts,start_time,end_time,mid_time,injection_time,failure_end_time,namespace,target_service,anomaly,users,load_duration_mins,wait_before_injection_sec,failure_duration_sec,loadgen_replicas,anomaly_params" > "$params_file"
  echo "\"exp_${EXPERIMENT_ID}\",\"$RUN_TS\",\"$start_time\",\"$end_time\",\"$mid_time\",\"$injection_time\",\"$failure_end_time\",\"$NAMESPACE\",\"$ms\",\"$anomaly\",$USERS,$LOAD_DURATION_MIN,$WAIT_BEFORE_INJECTION,$FAILURE_DURATION,$LOADGEN_REPLICAS,\"$anomaly_params\"" >> "$params_file"

  # ---- Resource consumption ----
  echo "[INFO] Collecting resource consumption for namespace=$NAMESPACE..."
  python3 resources_by_start_end_ns.py \
    --namespace "$NAMESPACE" \
    --start "$start_time" \
    --end "$end_time" \
    --file_resource "$run_dir/pod_resource_consumption.csv" \
    --file_baro    "$run_dir/pod_resource_baro.csv"

  # ---- Communication (FIXED FLAG: --output instead of --file_comm) ----
  echo "[INFO] Collecting communication data for namespace=$NAMESPACE..."
  python3 communication_by_start_end_ns2.py \
    --namespace "$NAMESPACE" \
    --start "$start_time" \
    --end "$end_time" \
    --output "$run_dir/pod_communication.csv"

  # ---- Events ----
  echo "[INFO] Collecting events for namespace=$NAMESPACE..."
  python3 events_by_start_end_ns.py \
    --namespace "$NAMESPACE" \
    --start "$start_time" \
    --end "$end_time" \
    --output "$run_dir/pod_events.csv"

}

# ========================================
# 6. MAIN LOOP OVER ALL services x anomalies
# ========================================

EXPERIMENT_START_TIME=$(date +"%Y-%m-%d %H:%M:%S")
echo "[INFO] Experiment start time: $EXPERIMENT_START_TIME"

for ms in "${PODS[@]}"; do
  for anomaly in "${ANOMALIES[@]}"; do
    echo
    echo "===== RUN: service=$ms anomaly=$anomaly ====="
    run_experiment "$ms" "$anomaly"
  done
done

echo
echo "✅ All experiments finished."
echo "📁 Per-run results under: $EXP_DIR/<service>/<anomaly>/<RUN_TS>/"

# ========================================
# 7. AGGREGATE ALL RUNS FOR THIS EXPERIMENT
# ========================================

echo
echo "[INFO] Aggregating all runs for experiment ID 'exp_${EXPERIMENT_ID}' (dir: $EXP_DIR)..."
python3 aggregation.py \
  --results_dir "$EXP_DIR" \
  --batch_id "exp_${EXPERIMENT_ID}"

echo "📁 Aggregated files are in: $EXP_DIR/"

EXPERIMENT_END_TIME=$(date +"%Y-%m-%d %H:%M:%S")
echo "[INFO] Experiment end time: $EXPERIMENT_END_TIME"

EXPERIMENT_META_DIR="$EXP_DIR/experiment"
mkdir -p "$EXPERIMENT_META_DIR"
EXPERIMENT_META_FILE="$EXPERIMENT_META_DIR/experiment_summary.txt"

cat > "$EXPERIMENT_META_FILE" <<EOF
Experiment ID: exp_${EXPERIMENT_ID}
Namespace: $NAMESPACE

Start time: $EXPERIMENT_START_TIME
End time:   $EXPERIMENT_END_TIME

Target services: ${PODS[*]}
Anomalies:       ${ANOMALIES[*]}

Users per replica:           $USERS
Load duration (minutes):     $LOAD_DURATION_MIN
Wait before injection (s):   $WAIT_BEFORE_INJECTION
Failure duration (s):        $FAILURE_DURATION
Loadgenerator replicas:      $LOADGEN_REPLICAS
Approx total users:          $((USERS * LOADGEN_REPLICAS))
Results directory:           $EXP_DIR
EOF

echo "[INFO] Saved experiment metadata to $EXPERIMENT_META_FILE"
