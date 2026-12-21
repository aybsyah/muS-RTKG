import argparse
import os
import subprocess
import math
import pandas as pd


def first_segment(name: str):
    """
    TrainTicket-safe fallback mapping from pod/workload names to service names.

    Main goal:
      ts-food-service-7457f7457d-79j8v    -> ts-food-service
      ts-order-service-5944499d74-rttvd   -> ts-order-service
      ts-travel-service-c8bfbd64b-zqksk   -> ts-travel-service

    Generic behavior:
      If the name looks like a Kubernetes pod name ending with
      '<replicaset-hash>-<pod-suffix>', remove the last two segments.
      If it has exactly 3 segments, remove only the last segment.
      Otherwise keep the name unchanged for short names.
    """
    if not isinstance(name, str):
        return name

    s = name.strip()
    if not s:
        return s

    parts = s.split("-")

    # Example: service-abc-123 -> service-abc
    if len(parts) == 3:
        return "-".join(parts[:-1])

    # Example: redis-cart -> redis-cart
    if len(parts) <= 2:
        return s

    # Example: ts-food-service-7457f7457d-79j8v -> ts-food-service
    return "-".join(parts[:-2])


def build_deployment_list(namespace: str):
    """
    Use kubectl to get all deployment names in a namespace.
    This is the preferred mapping method when running on the VM/cluster.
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
                'jsonpath={range .items[*]}{.metadata.name}{"\\n"}{end}',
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
      3) Else -> TrainTicket-safe fallback first_segment(name)
    """
    if not isinstance(name, str):
        return name

    s = name.strip()
    if not s:
        return s

    if namespace not in ns_deployments:
        ns_deployments[namespace] = build_deployment_list(namespace)

    deps = ns_deployments[namespace]

    if s in deps:
        return s

    # Prefer the longest deployment name first so ts-food-service is matched
    # before any shorter prefix, if such a case exists.
    for dep in sorted(deps, key=len, reverse=True):
        if s.startswith(dep + "-"):
            return dep

    return first_segment(s)


def safe_to_datetime(val):
    """
    Safe datetime parsing in UTC.
    This fixes comparisons between timezone-aware and timezone-naive timestamps.
    """
    try:
        if val is None:
            return None
        if isinstance(val, float) and math.isnan(val):
            return None

        s = str(val).strip()
        if not s:
            return None

        return pd.to_datetime(s, utc=True, errors="coerce")
    except Exception:
        return None


def detect_timestamp_column(df: pd.DataFrame):
    """
    Detect the timestamp column in a dataframe.
    """
    for cand in ["timestamp", "time", "ts"]:
        if cand in df.columns:
            return cand
    return None


def trim_after_failure_end(df: pd.DataFrame, fail_end_ts):
    """
    Keep only rows where timestamp <= failure_end_time.
    If no timestamp column or no failure_end_time, return df unchanged.
    """
    if df is None or df.empty or fail_end_ts is None:
        return df

    ts_col = detect_timestamp_column(df)
    if ts_col is None:
        return df

    try:
        ts_series = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
        mask = ts_series.notna() & (ts_series <= fail_end_ts)
        return df.loc[mask].copy()
    except Exception as e:
        print(f"[WARN] Failed to trim dataframe with failure_end_time: {e}")
        return df


def add_failure_window_column(df: pd.DataFrame, inj_ts, fail_end_ts):
    """
    Add in_failure_window column:
      1 if injection_time <= timestamp <= failure_end_time
      0 otherwise
    """
    if df is None or df.empty:
        return df

    ts_col = detect_timestamp_column(df)
    if ts_col is None or inj_ts is None or fail_end_ts is None:
        df["in_failure_window"] = 0
        return df

    try:
        ts_series = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
        df["in_failure_window"] = (
            ts_series.notna()
            & (ts_series >= inj_ts)
            & (ts_series <= fail_end_ts)
        ).astype(int)
        return df
    except Exception as e:
        print(f"[WARN] Failed to compute in_failure_window: {e}")
        df["in_failure_window"] = 0
        return df


def process_run_directory(root: str, ns_deployments: dict):
    """
    Process one run directory containing params.csv.
    Returns:
      comm_df, events_df, res_df
    """
    params_path = os.path.join(root, "params.csv")
    if not os.path.exists(params_path):
        return None, None, None

    try:
        params_df = pd.read_csv(params_path)
    except Exception as e:
        print(f"[WARN] Cannot read {params_path}: {e}")
        return None, None, None

    if params_df.empty:
        return None, None, None

    meta = params_df.iloc[0].to_dict()

    start_time = meta.get("start_time")
    end_time = meta.get("end_time")
    mid_time = meta.get("mid_time")
    namespace = meta.get("namespace")
    target_service = meta.get("target_service")
    injection_time = meta.get("injection_time")
    failure_end_time = meta.get("failure_end_time")
    failure_type = meta.get("failure_type") or meta.get("anomaly")
    experiment_id = meta.get("experiment_id")
    run_ts = meta.get("run_ts")

    start_ts = safe_to_datetime(start_time)
    end_ts = safe_to_datetime(end_time)
    mid_ts = safe_to_datetime(mid_time)
    inj_ts = safe_to_datetime(injection_time)
    fail_end_ts = safe_to_datetime(failure_end_time)

    # Optional offset used by the original scripts to avoid marking warm-up seconds.
    if inj_ts is not None:
        inj_ts = inj_ts + pd.Timedelta(seconds=15)

    if mid_ts is None and start_ts is not None and end_ts is not None:
        try:
            mid_ts = start_ts + (end_ts - start_ts) / 2
        except Exception:
            mid_ts = None

    comm_df = None
    events_df = None
    res_df = None

    # =========================
    # 1) Communication
    # =========================
    comm_path = os.path.join(root, "pod_communication.csv")
    if os.path.exists(comm_path):
        try:
            dfc = pd.read_csv(comm_path)
            dfc = trim_after_failure_end(dfc, fail_end_ts)

            if not dfc.empty:
                dfc["experiment_start"] = start_time
                dfc["experiment_end"] = end_time
                dfc["namespace"] = namespace
                dfc["failure_type"] = failure_type
                dfc["target_service"] = target_service

                if experiment_id is not None:
                    dfc["experiment_id"] = experiment_id
                if run_ts is not None:
                    dfc["run_ts"] = run_ts

                if "source_workload" in dfc.columns:
                    dfc["source_raw"] = dfc["source_workload"]
                    dfc["source"] = dfc["source_workload"].apply(
                        lambda x: map_to_service(namespace, x, ns_deployments)
                    )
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

                dfc = add_failure_window_column(dfc, inj_ts, fail_end_ts)

                if target_service:
                    dfc["src_is_target"] = (dfc["source"] == target_service).astype(int)
                    dfc["dst_is_target"] = (dfc["destination"] == target_service).astype(int)

                    dfc["src_under_failure"] = (
                        (dfc["src_is_target"] == 1)
                        & (dfc["in_failure_window"] == 1)
                    ).astype(int)

                    dfc["dst_under_failure"] = (
                        (dfc["dst_is_target"] == 1)
                        & (dfc["in_failure_window"] == 1)
                    ).astype(int)
                else:
                    dfc["src_is_target"] = 0
                    dfc["dst_is_target"] = 0
                    dfc["src_under_failure"] = 0
                    dfc["dst_under_failure"] = 0

                dfc["edge_under_failure"] = (
                    (dfc["src_under_failure"] == 1)
                    | (dfc["dst_under_failure"] == 1)
                ).astype(int)

                comm_df = dfc

        except Exception as e:
            print(f"[WARN] Cannot process {comm_path}: {e}")

    # =========================
    # 2) Events
    # =========================
    events_path = os.path.join(root, "pod_events.csv")
    if os.path.exists(events_path):
        try:
            dfe = pd.read_csv(events_path)
            dfe = trim_after_failure_end(dfe, fail_end_ts)

            if not dfe.empty:
                dfe["experiment_start"] = start_time
                dfe["experiment_end"] = end_time
                dfe["namespace"] = namespace
                dfe["failure_type"] = failure_type
                dfe["target_service"] = target_service

                if experiment_id is not None:
                    dfe["experiment_id"] = experiment_id
                if run_ts is not None:
                    dfe["run_ts"] = run_ts

                if "pod_name" in dfe.columns:
                    dfe["pod_raw"] = dfe["pod_name"]
                    dfe["pod"] = dfe["pod_name"].apply(
                        lambda x: map_to_service(namespace, x, ns_deployments)
                    )
                    dfe.drop(columns=["pod_name"], inplace=True)
                else:
                    dfe["pod_raw"] = pd.NA
                    dfe["pod"] = pd.NA

                dfe = add_failure_window_column(dfe, inj_ts, fail_end_ts)

                if target_service:
                    dfe["pod_is_target"] = (dfe["pod"] == target_service).astype(int)
                    dfe["pod_under_failure"] = (
                        (dfe["pod_is_target"] == 1)
                        & (dfe["in_failure_window"] == 1)
                    ).astype(int)
                else:
                    dfe["pod_is_target"] = 0
                    dfe["pod_under_failure"] = 0

                events_df = dfe

        except Exception as e:
            print(f"[WARN] Cannot process {events_path}: {e}")

    # =========================
    # 3) Resource consumption
    # =========================
    res_path = os.path.join(root, "pod_resource_consumption.csv")
    if os.path.exists(res_path):
        try:
            dfr = pd.read_csv(res_path)
            dfr = trim_after_failure_end(dfr, fail_end_ts)

            if not dfr.empty:
                dfr["experiment_start"] = start_time
                dfr["experiment_end"] = end_time
                dfr["namespace"] = namespace
                dfr["failure_type"] = failure_type
                dfr["target_service"] = target_service

                if experiment_id is not None:
                    dfr["experiment_id"] = experiment_id
                if run_ts is not None:
                    dfr["run_ts"] = run_ts

                if "pod" in dfr.columns:
                    dfr["pod_raw"] = dfr["pod"]
                    dfr["pod"] = dfr["pod"].apply(
                        lambda x: map_to_service(namespace, x, ns_deployments)
                    )
                else:
                    dfr["pod_raw"] = pd.NA
                    dfr["pod"] = pd.NA

                dfr = add_failure_window_column(dfr, inj_ts, fail_end_ts)

                if target_service:
                    dfr["pod_is_target"] = (dfr["pod"] == target_service).astype(int)
                    dfr["pod_under_failure"] = (
                        (dfr["pod_is_target"] == 1)
                        & (dfr["in_failure_window"] == 1)
                    ).astype(int)
                else:
                    dfr["pod_is_target"] = 0
                    dfr["pod_under_failure"] = 0

                res_df = dfr

        except Exception as e:
            print(f"[WARN] Cannot process {res_path}: {e}")

    return comm_df, events_df, res_df


def aggregate_all_experiments(results_root: str, output_dir: str = None):
    """
    Walk through all experiments under results_root,
    process each run directory containing params.csv,
    then write aggregated CSVs.
    """
    if output_dir is None:
        output_dir = results_root

    os.makedirs(output_dir, exist_ok=True)

    comm_frames = []
    events_frames = []
    res_frames = []

    ns_deployments = {}
    run_count = 0

    for root, dirs, files in os.walk(results_root):
        if "params.csv" not in files:
            continue

        print(f"[INFO] Processing run directory: {root}")
        comm_df, events_df, res_df = process_run_directory(root, ns_deployments)

        if comm_df is not None and not comm_df.empty:
            comm_frames.append(comm_df)

        if events_df is not None and not events_df.empty:
            events_frames.append(events_df)

        if res_df is not None and not res_df.empty:
            res_frames.append(res_df)

        run_count += 1

    print(f"[INFO] Total run directories processed: {run_count}")

    if comm_frames:
        comm_all = pd.concat(comm_frames, ignore_index=True)
        out_comm = os.path.join(output_dir, "aggregated_pod_communication.csv")
        comm_all.to_csv(out_comm, index=False)
        print(f"[OK] Aggregated communication -> {out_comm}")
    else:
        print("[INFO] No communication data found.")

    if events_frames:
        events_all = pd.concat(events_frames, ignore_index=True)
        out_events = os.path.join(output_dir, "aggregated_pod_events.csv")
        events_all.to_csv(out_events, index=False)
        print(f"[OK] Aggregated events -> {out_events}")
    else:
        print("[INFO] No events data found.")

    if res_frames:
        res_all = pd.concat(res_frames, ignore_index=True)
        out_res = os.path.join(output_dir, "aggregated_pod_resource_consumption.csv")
        res_all.to_csv(out_res, index=False)
        print(f"[OK] Aggregated resource consumption -> {out_res}")
    else:
        print("[INFO] No resource consumption data found.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results_root",
        required=True,
        help="Root folder containing all TrainTicket experiments, e.g. results/train-ticket",
    )
    parser.add_argument(
        "--output_dir",
        required=False,
        default=None,
        help="Output folder for aggregated CSVs. Default: same as results_root",
    )
    args = parser.parse_args()

    aggregate_all_experiments(args.results_root, args.output_dir)
