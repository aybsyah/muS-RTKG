import argparse
import os
import subprocess
import math
import pandas as pd


def first_segment(name: str):
    """
    Keep only the first segment before the first '-'.
    Examples:
      'frontend-5fddf7cc88-hjkl' -> 'frontend'
      'cartservice-abc-123'     -> 'cartservice'
      'redis-cart'              -> 'redis'
    """
    if not isinstance(name, str):
        return name
    s = name.strip()
    if not s:
        return s
    return s.split("-", 1)[0]


def build_deployment_list(namespace: str):
    """
    Use kubectl to get all deployment names in a namespace.
    """
    try:
        result = subprocess.run(
            [
                "kubectl",
                "-n",
                namespace,
                "get",
                "deployments.apps",
                "-o",
                "jsonpath={range .items[*]}{.metadata.name}{\"\\n\"}{end}",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        names = [ln.strip() for ln in result.stdout.splitlines() if ln.strip()]
        print(f"[INFO] Namespace '{namespace}': found {len(names)} deployments.")
        return names
    except Exception as e:
        print(f"[WARN] Failed to get deployments for namespace '{namespace}': {e}")
        return []


def map_to_service(namespace: str, name: str, ns_deployments: dict):
    """
    Map a pod/workload name to a deployment-based service name:

      1) If equals a deployment name -> that deployment
      2) If starts with '<deployment>-' -> that deployment
      3) Else -> first_segment(name)
    """
    if not isinstance(name, str):
        return name
    s = name.strip()
    if not s:
        return s

    if namespace not in ns_deployments:
        ns_deployments[namespace] = build_deployment_list(namespace)
    deps = ns_deployments[namespace]

    # 1) Exact match
    if s in deps:
        return s

    # 2) Prefix <dep>-
    for dep in deps:
        if s.startswith(dep + "-"):
            return dep

    # 3) Fallback
    return first_segment(s)


def aggregate_results(base_dir: str):
    """
    Walks results/<namespace>/exp_<ID>/<service>/<anomaly>/<RUN_TS>/, reads:
      - pod_communication.csv
      - pod_events.csv
      - pod_resource_consumption.csv
      - params.csv

    Writes aggregated CSVs into:
      base_dir/aggregated_pod_communication.csv
      base_dir/aggregated_pod_events.csv
      base_dir/aggregated_pod_resource_consumption.csv

    Canonical naming:
      - Communication:  source/destination = deployment/service names
                        source_raw/destination_raw keep original workloads
      - Events:         pod = canonical service; pod_raw keeps original pod_name
      - Resources:      pod = canonical service; pod_raw keeps original pod
    """
    comm_frames = []
    events_frames = []
    res_frames = []

    # Cache: namespace -> [deployment names]
    ns_deployments = {}

    # Walk results tree under this experiment dir
    for root, dirs, files in os.walk(base_dir):
        if "params.csv" not in files:
            continue

        params_path = os.path.join(root, "params.csv")
        try:
            params_df = pd.read_csv(params_path)
        except Exception as e:
            print(f"[WARN] Cannot read {params_path}: {e}")
            continue

        if params_df.empty:
            continue

        # Each run_dir has exactly one row in params.csv in our design
        meta = params_df.iloc[0].to_dict()

        # Basic metadata (support both old and new params.csv schemas)
        start_time = meta.get("start_time")
        end_time = meta.get("end_time")
        mid_time = meta.get("mid_time")
        namespace = meta.get("namespace")
        target_service = meta.get("target_service")
        injection_time = meta.get("injection_time")
        failure_end_time = meta.get("failure_end_time")

        # failure_type was the old name; anomaly is the new one
        failure_type = meta.get("failure_type") or meta.get("anomaly")

        # Optional experiment/run identifiers (new schema)
        experiment_id = meta.get("experiment_id")
        run_ts = meta.get("run_ts")

        # Parse timestamps once so we can split runs into "normal" (first half)
        # and "under failure" (second half).
        def _safe_to_datetime(val):
            try:
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    return None
                s = str(val).strip()
                if not s:
                    return None
                return pd.to_datetime(s)
            except Exception:
                return None

        start_ts = _safe_to_datetime(start_time)
        end_ts = _safe_to_datetime(end_time)
        mid_ts = _safe_to_datetime(mid_time)
        inj_ts = _safe_to_datetime(injection_time)
        fail_end_ts = _safe_to_datetime(failure_end_time)
        inj_ts = inj_ts + pd.Timedelta(seconds=15)
        fail_end_ts= fail_end_ts + pd.Timedelta(seconds=15)
        # If mid_time is not explicitly provided (old experiments),
        # approximate it as halfway between start and end.
        if mid_ts is None and start_ts is not None and end_ts is not None:
            try:
                mid_ts = start_ts + (end_ts - start_ts) / 2
            except Exception:
                mid_ts = None

        # =========================
        # 1) Communication
        # =========================
        comm_path = os.path.join(root, "pod_communication.csv")
        if os.path.exists(comm_path):
            try:
                dfc = pd.read_csv(comm_path)

                # Experiment metadata
                dfc["experiment_start"] = start_time
                dfc["experiment_end"] = end_time
                dfc["namespace"] = namespace
                dfc["failure_type"] = failure_type
                dfc["target_service"] = target_service
                if experiment_id is not None:
                    dfc["experiment_id"] = experiment_id
                if run_ts is not None:
                    dfc["run_ts"] = run_ts

                # Raw and canonical names
                if "source_workload" in dfc.columns:
                    dfc["source_raw"] = dfc["source_workload"]
                    dfc["source"] = dfc["source_workload"].apply(
                        lambda x: map_to_service(namespace, x, ns_deployments)
                    )
                    # optional: drop the original column to avoid confusion
                    dfc.drop(columns=["source_workload"], inplace=True)
                else:
                    dfc["source_raw"] = pd.NA
                    dfc["source"] = pd.NA

                if "destination_workload" in dfc.columns:
                    dfc["destination_raw"] = dfc["destination_workload"]
                    dfc["destination"] = dfc["destination_workload"].apply(
                        lambda x: map_to_service(namespace, x, ns_deployments)
                    )
                    dfc.drop(columns=["destination_workload"], inplace=True)
                else:
                    dfc["destination_raw"] = pd.NA
                    dfc["destination"] = pd.NA

                # Determine which rows belong to the failure window (second half)
                # Default: mark the whole run as "in failure" if we cannot compute mid_ts.
                ts_col = None
                for cand in ["timestamp", "time", "ts"]:
                    if cand in dfc.columns:
                        ts_col = cand
                        break

                if inj_ts is not None and fail_end_ts is not None and ts_col is not None:
                 ts_series = pd.to_datetime(dfc[ts_col])
                 dfc["in_failure_window"] = ((ts_series >= inj_ts) & (ts_series <= fail_end_ts)).astype(int)
                else:
                  dfc["in_failure_window"] = 0

                # Flags: is src/dst the failed service AND in failure window?
                if target_service:
                    dfc["src_is_target"] = (dfc["source"] == target_service).astype(int)
                    dfc["dst_is_target"] = (dfc["destination"] == target_service).astype(int)
                    dfc["src_under_failure"] = (
                        (dfc["src_is_target"] == 1) & (dfc["in_failure_window"] == 1)
                    ).astype(int)
                    dfc["dst_under_failure"] = (
                        (dfc["dst_is_target"] == 1) & (dfc["in_failure_window"] == 1)
                    ).astype(int)
                else:
                    dfc["src_is_target"] = 0
                    dfc["dst_is_target"] = 0
                    dfc["src_under_failure"] = 0
                    dfc["dst_under_failure"] = 0

                dfc["edge_under_failure"] = (
                    (dfc["src_under_failure"] == 1) | (dfc["dst_under_failure"] == 1)
                ).astype(int)

                comm_frames.append(dfc)
            except Exception as e:
                print(f"[WARN] Cannot read {comm_path}: {e}")

        # =========================
        # 2) Events
        # =========================
        events_path = os.path.join(root, "pod_events.csv")
        if os.path.exists(events_path):
            try:
                dfe = pd.read_csv(events_path)

                dfe["experiment_start"] = start_time
                dfe["experiment_end"] = end_time
                dfe["namespace"] = namespace
                dfe["failure_type"] = failure_type
                dfe["target_service"] = target_service
                if experiment_id is not None:
                    dfe["experiment_id"] = experiment_id
                if run_ts is not None:
                    dfe["run_ts"] = run_ts

                # Raw + canonical pod name
                if "pod_name" in dfe.columns:
                    dfe["pod_raw"] = dfe["pod_name"]
                    dfe["pod"] = dfe["pod_name"].apply(
                        lambda x: map_to_service(namespace, x, ns_deployments)
                    )
                    dfe.drop(columns=["pod_name"], inplace=True)
                else:
                    dfe["pod_raw"] = pd.NA
                    dfe["pod"] = pd.NA

                events_frames.append(dfe)
            except Exception as e:
                print(f"[WARN] Cannot read {events_path}: {e}")

        # =========================
        # 3) Resource consumption
        # =========================
        res_path = os.path.join(root, "pod_resource_consumption.csv")
        if os.path.exists(res_path):
            try:
                dfr = pd.read_csv(res_path)

                dfr["experiment_start"] = start_time
                dfr["experiment_end"] = end_time
                dfr["namespace"] = namespace
                dfr["failure_type"] = failure_type
                dfr["target_service"] = target_service
                if experiment_id is not None:
                    dfr["experiment_id"] = experiment_id
                if run_ts is not None:
                    dfr["run_ts"] = run_ts

                # Raw + canonical pod
                if "pod" in dfr.columns:
                    dfr["pod_raw"] = dfr["pod"]
                    dfr["pod"] = dfr["pod"].apply(
                        lambda x: map_to_service(namespace, x, ns_deployments)
                    )
                else:
                    dfr["pod_raw"] = pd.NA
                    dfr["pod"] = pd.NA

                # Determine which rows belong to the failure window (second half)
                ts_col = None
                for cand in ["timestamp", "time", "ts"]:
                    if cand in dfr.columns:
                        ts_col = cand
                        break

                if inj_ts is not None and fail_end_ts is not None and ts_col is not None:
                 ts_series = pd.to_datetime(dfr[ts_col])
                 dfr["in_failure_window"] = ((ts_series >= inj_ts) & (ts_series <= fail_end_ts)).astype(int)
                else:
                  dfr["in_failure_window"] = 0

                # Flags for pod-level failure (only target service in second half)
                if target_service:
                    dfr["pod_is_target"] = (dfr["pod"] == target_service).astype(int)
                    dfr["pod_under_failure"] = (
                        (dfr["pod_is_target"] == 1) & (dfr["in_failure_window"] == 1)
                    ).astype(int)
                else:
                    dfr["pod_is_target"] = 0
                    dfr["pod_under_failure"] = 0

                res_frames.append(dfr)
            except Exception as e:
                print(f"[WARN] Cannot read {res_path}: {e}")

    # =========================
    # Write aggregated files
    # =========================
    if comm_frames:
        comm_all = pd.concat(comm_frames, ignore_index=True)
        out_comm = os.path.join(base_dir, "aggregated_pod_communication.csv")
        comm_all.to_csv(out_comm, index=False)
        print(f"[OK] Aggregated communication -> {out_comm}")
    else:
        print("[INFO] No communication CSVs found to aggregate for this experiment.")

    if events_frames:
        events_all = pd.concat(events_frames, ignore_index=True)
        out_events = os.path.join(base_dir, "aggregated_pod_events.csv")
        events_all.to_csv(out_events, index=False)
        print(f"[OK] Aggregated events -> {out_events}")
    else:
        print("[INFO] No events CSVs found to aggregate for this experiment.")

    if res_frames:
        res_all = pd.concat(res_frames, ignore_index=True)
        out_res = os.path.join(base_dir, "aggregated_pod_resource_consumption.csv")
        res_all.to_csv(out_res, index=False)
        print(f"[OK] Aggregated resource consumption -> {out_res}")
    else:
        print("[INFO] No resource consumption CSVs found to aggregate for this experiment.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results_dir",
        required=True,
        help="Experiment dir, e.g. 'results/online-boutique/exp_1'",
    )
    parser.add_argument(
        "--batch_id",
        required=False,
        help="Unused (kept for compatibility), experiment ID is inferred from results_dir.",
    )
    args = parser.parse_args()
    aggregate_results(args.results_dir)

