import os
import argparse
from datetime import datetime
import pandas as pd
from prometheus_api_client import PrometheusConnect, MetricRangeDataFrame


def query_to_csv(prom, query, start_dt, end_dt, out_path, step="30s"):
    """
    Run a Prometheus range query (raw PromQL) and dump to CSV.
    Uses custom_query_range, not get_metric_range_data.
    """
    print(f"[PY] Querying Prometheus: {query}")
    metric_data = prom.custom_query_range(
        query=query,
        start_time=start_dt,
        end_time=end_dt,
        step=step,
    )

    if not metric_data:
        print(f"[PY] No data for query, skipping: {query}")
        return

    # Convert to MetricRangeDataFrame and save
    df = MetricRangeDataFrame(metric_data)
    df.to_csv(out_path, index=False)
    print(f"[PY] Saved metrics to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prom_url", required=True)
    parser.add_argument("--start_time", required=True)
    parser.add_argument("--end_time", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--service", required=True)
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()

    prom = PrometheusConnect(url=args.prom_url, disable_ssl=True)

    start_dt = datetime.strptime(args.start_time, "%Y-%m-%d %H:%M:%S")
    end_dt = datetime.strptime(args.end_time, "%Y-%m-%d %H:%M:%S")

    service = args.service
    ns = args.namespace
    run_dir = args.run_dir
    os.makedirs(run_dir, exist_ok=True)

    # ----- YOUR QUERIES (same as before, just reused) -----

    cpu_query = (
        'sum(rate(container_cpu_usage_seconds_total{namespace="%s",pod=~"%s-.*",'
        'container!="POD",container!=""}[1m])) by (pod)'
    ) % (ns, service)

    mem_query = (
        'sum(container_memory_working_set_bytes{namespace="%s",pod=~"%s-.*",'
        'container!="POD",container!=""}) by (pod)'
    ) % (ns, service)

    net_query = (
        'sum(rate(container_network_receive_bytes_total{namespace="%s",pod=~"%s-.*"}[1m])) by (pod)'
    ) % (ns, service)

    cpu_out = os.path.join(run_dir, "cpu_metrics.csv")
    mem_out = os.path.join(run_dir, "memory_metrics.csv")
    net_out = os.path.join(run_dir, "net_metrics.csv")

    # You can tune the step if you want finer / coarser resolution
    step = "30s"

    query_to_csv(prom, cpu_query, start_dt, end_dt, cpu_out, step=step)
    query_to_csv(prom, mem_query, start_dt, end_dt, mem_out, step=step)
    query_to_csv(prom, net_query, start_dt, end_dt, net_out, step=step)


if __name__ == "__main__":
    main()

