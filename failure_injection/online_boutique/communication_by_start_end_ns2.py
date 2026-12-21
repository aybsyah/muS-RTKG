import pandas as pd
import numpy as np
from datetime import datetime
from datetime import date
#import matplotlib.pyplot as plt
#import networkx as nx
#import raphtory as rp
import datetime
from dateutil.relativedelta import relativedelta
from prometheus_api_client import PrometheusConnect, MetricsList, Metric, MetricSnapshotDataFrame, MetricRangeDataFrame


import os
import csv
from datetime import datetime
from kubernetes import client, config
import pytz
import datetime
from pytz import timezone
import argparse


prom = PrometheusConnect(url ="http://localhost:9090", disable_ssl=True)
#prom = PrometheusConnect(url ="http://localhost:8080", disable_ssl=True)



def get_ms_comms_1s(
    prom,
    start,
    end,
    csv_file,
    namespace="upm",
    window="[2m]",            # good for a 15s scrape; use >= [1m]
    step="1s",                # 1-second timestamps
    include_protocol=False,   # True => keep request_protocol in grouping
    bytes_metric="response",  # "response" -> istio_response_bytes_sum, "request" -> istio_request_bytes_sum
    round_counts=True        # round integer-like columns for CSV
    ):
    """
    Returns a DataFrame with per-second rows and columns:
      ['source_workload','destination_workload','timestamp',
       'total_request','new_request','success_count','error_count',
       'success_rate','error_rate','average_latency',
       'p50_latency','p90_latency','p99_latency',
       'istio_request_bytes','throughput','request_rate']
    Units:
      - request_rate: req/s
      - throughput, istio_request_bytes: bytes/s and bytes/s (per-second volume)
      - average_latency, p* : seconds
    """
    labels = ["source_workload", "destination_workload"]
    if include_protocol:
        labels.append("request_protocol")
    by = ",".join(labels)

    bytes_series = "istio_response_bytes_sum" if bytes_metric == "response" else "istio_request_bytes_sum"

    def q(expr):
        return MetricRangeDataFrame(
            prom.custom_query_range(expr, start_time=start, end_time=end, step=step)
        )

    def norm(df, value_name):
        """Normalize MetricRangeDataFrame to have columns: <present_labels> + ['timestamp', value_name]."""
        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(df)

        if "timestamp" not in df.columns:
            df = df.reset_index()
        if "timestamp" not in df.columns and "ds" in df.columns:
            df = df.rename(columns={"ds": "timestamp"})
        if "timestamp" not in df.columns and "time" in df.columns:
            df = df.rename(columns={"time": "timestamp"})
        if "timestamp" not in df.columns and "index" in df.columns and pd.api.types.is_datetime64_any_dtype(df["index"]):
            df = df.rename(columns={"index": "timestamp"})

        if "value" not in df.columns:
            raise ValueError("Expected 'value' in MetricRangeDataFrame.")

        present_labels = [c for c in labels if c in df.columns]
        keep = present_labels + ["timestamp", "value"]
        df = df[keep].copy()
        df = df.rename(columns={"value": value_name})
        return df, present_labels

    # -------- Base PromQL --------
    total_rps_q = f'''
      sum by ({by}) (
        rate(istio_requests_total{{namespace="{namespace}", reporter="destination"}}{window})
      )
    '''
    http_succ_rps_q = f'''
      sum by ({by}) (
        rate(istio_requests_total{{namespace="{namespace}", reporter="destination",
                                  request_protocol="http", response_code=~"2.."}}{window})
      )
    '''
    # IMPORTANT: escape backslash for PromQL via Python string (\\.)
    grpc_succ_rps_q = f'''
      sum by ({by}) (
        rate(istio_requests_total{{namespace="{namespace}", reporter="destination",
                                  request_protocol="grpc", grpc_response_status=~"0(\\\\.0)?"}}{window})
      )
    '''
    lat_sum_rate_ms_q = f'''
      sum by ({by}) (
        rate(istio_request_duration_milliseconds_sum{{namespace="{namespace}", reporter="destination"}}{window})
      )
    '''
    lat_cnt_rate_q = f'''
      sum by ({by}) (
        rate(istio_request_duration_milliseconds_count{{namespace="{namespace}", reporter="destination"}}{window})
      )
    '''
    bytes_rate_q = f'''
      sum by ({by}) (
        rate({bytes_series}{{namespace="{namespace}", reporter="destination"}}{window})
      )
    '''

    # -------- Fetch + normalize (base KPIs) --------
    rps,       present_labels = norm(q(total_rps_q),        "request_rate")
    http_succ, _              = norm(q(http_succ_rps_q),    "http_succ_rps")
    grpc_succ, _              = norm(q(grpc_succ_rps_q),    "grpc_succ_rps")
    lat_sum,   _              = norm(q(lat_sum_rate_ms_q),  "lat_sum_rate_ms")
    lat_cnt,   _              = norm(q(lat_cnt_rate_q),     "lat_cnt_rate")
    bps,       _              = norm(q(bytes_rate_q),       "throughput_Bps")

    key = present_labels + ["timestamp"]

    out = rps.merge(http_succ, on=key, how="outer") \
             .merge(grpc_succ, on=key, how="outer") \
             .merge(lat_sum,   on=key, how="outer") \
             .merge(lat_cnt,   on=key, how="outer") \
             .merge(bps,       on=key, how="outer")

    for c in ["request_rate","http_succ_rps","grpc_succ_rps","lat_sum_rate_ms","lat_cnt_rate","throughput_Bps"]:
        if c in out.columns:
            out[c] = out[c].fillna(0.0)

    # -------- Percentiles from histogram buckets --------
    # Requires istio_request_duration_milliseconds_bucket
    p50_q = f'''
      histogram_quantile(0.50,
        sum by (le, {by}) (
          rate(istio_request_duration_milliseconds_bucket{{namespace="{namespace}", reporter="destination"}}{window})
        )
      )
    '''
    p90_q = f'''
      histogram_quantile(0.90,
        sum by (le, {by}) (
          rate(istio_request_duration_milliseconds_bucket{{namespace="{namespace}", reporter="destination"}}{window})
        )
      )
    '''
    p99_q = f'''
      histogram_quantile(0.99,
        sum by (le, {by}) (
          rate(istio_request_duration_milliseconds_bucket{{namespace="{namespace}", reporter="destination"}}{window})
        )
      )
    '''

    p50, _ = norm(q(p50_q), "p50_latency_ms")
    p90, _ = norm(q(p90_q), "p90_latency_ms")
    p99, _ = norm(q(p99_q), "p99_latency_ms")

    out = out.merge(p50, on=key, how="outer") \
             .merge(p90, on=key, how="outer") \
             .merge(p99, on=key, how="outer")

    out[["p50_latency_ms","p90_latency_ms","p99_latency_ms"]] = \
        out[["p50_latency_ms","p90_latency_ms","p99_latency_ms"]].fillna(0.0)

    # -------- KPIs (per second) --------
    out["succ_rps"]            = out["http_succ_rps"] + out["grpc_succ_rps"]
    out["error_rps"]           = (out["request_rate"] - out["succ_rps"]).clip(lower=0)
    out["new_request"]         = out["request_rate"]            # req/s -> per 1s volume
    out["success_count"]       = out["succ_rps"]
    out["error_count"]         = out["error_rps"]
    out["istio_request_bytes"] = out["throughput_Bps"]          # bytes/s -> per 1s volume

    # cumulative total per edge
    out = out.sort_values(key)
    out["total_request"] = out.groupby(present_labels, dropna=False)["new_request"].cumsum()

    # ratios & avg latency
    with pd.option_context('mode.use_inf_as_na', True):
        out["success_rate"]    = (out["succ_rps"] / out["request_rate"]).fillna(0.0)
        out["error_rate"]      = 1 - out["success_rate"]
        out["average_latency"] = (out["lat_sum_rate_ms"] / out["lat_cnt_rate"] / 1000.0).fillna(0.0)

    # convert percentile ms -> seconds
    out["p50_latency"] = out["p50_latency_ms"] / 1000.0
    out["p90_latency"] = out["p90_latency_ms"] / 1000.0
    out["p99_latency"] = out["p99_latency_ms"] / 1000.0

    out["throughput"] = out["throughput_Bps"]

    # Final columns (only labels actually present are kept)
    cols = present_labels + [
        "timestamp",
        "total_request","new_request","success_count","error_count",
        "success_rate","error_rate","average_latency",
        "p50_latency","p90_latency","p99_latency",
        "istio_request_bytes","throughput","request_rate"
    ]
    out = out[cols]

    # Optional rounding for nicer CSV
    if round_counts:
        for c in ["total_request","new_request","success_count","error_count","istio_request_bytes"]:
            if c in out.columns:
                out[c] = out[c].round().astype(int)

    out.to_csv(csv_file, index=True)



'''

ns="ob"
start="2025-04-16 19:30:00"
end="2025-04-16 19:50:00"
start = datetime.datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
end = datetime.datetime.strptime(end, "%Y-%m-%d %H:%M:%S")
print("Start: ", start, "End: ", end)'''


def gen_metric_all(metric,ns,start,end,freq):
    #a=prom.custom_query_range(metric+'{namespace="ob", reporter="destination", request_protocol="http" , response_code="200",}',start, end,freq)
    a=prom.custom_query_range(metric+'{namespace="'+ns+'", reporter="destination",}',start, end,freq)
    #a=prom.custom_query_range(metric+'{namespace="'+ns+'",}',start, end, freq)
    metric_df9  = MetricRangeDataFrame(a)
    data=metric_df9[['source_workload', 'destination_workload','request_protocol','response_flags','reporter','response_code','grpc_response_status','value']]
    data=data.sort_values(by='timestamp')
    data = data[data['source_workload'] != "unknown"]

    # Get all unique values from the response_code column
    unique_response_codes = data['response_code'].unique()
    print(unique_response_codes)

    # Get all unique values from the grpc_response_status column
    unique_grpc_response_codes = data['grpc_response_status'].unique()
    print(unique_grpc_response_codes)


    # Get all unique values from the response_flags column
    unique_response_flags = data['response_flags'].unique()
    print(unique_response_flags)

    # Get all unique values from the request_protocol column
    unique_request_protocol = data['request_protocol'].unique()
    print(unique_request_protocol)
    return data



'''def gen_metric(metric,ns, start,end,freq):
    #To avoid getting duplicate data, we beed separate query for each response code
    #a=prom.custom_query_range(metric+'{namespace="ob",}',start, end,freq)
    a=prom.custom_query_range(metric+'{namespace="'+ns+'",}',start, end, freq)
    #print(a)
    metric_df  = MetricRangeDataFrame(a)
    metric_df=metric_df[['instance', 'pod', 'container','value']]
    #metric_df = metric_df[metric_df['container'] != '']
    metric_df = metric_df[metric_df['container'].notna()]
    metric_df=metric_df.drop_duplicates()
    metric_df = metric_df.drop(metric_df[metric_df['container'] == 'istio-proxy'].index)
    metric_df = metric_df[~metric_df['pod'].str.startswith('load')]
    metric_df = metric_df[~metric_df['pod'].str.startswith('redis')]
    #metric_df = metric_df[~metric_df['pod'].str.startswith('front')]
    
    metric_df.rename(columns={'value':metric}, inplace=True)
    #metric_df = metric_df.sort_values(by=['timestamp', 'pod'], ascending=[True, True], na_position='last')
    metric_df = metric_df.sort_values(by=['pod','timestamp'], ascending=[True, True], na_position='last')

    #mergedData0.to_csv(name, index=True)
    return metric_df'''



def collect_resource_consumption(ns: str, csv_file: str, start: datetime, end: datetime):
    #Merge all files
    a=gen_metric_all('istio_requests_total', ns, start,end,1)
    a.columns = ['source_workload', 'destination_workload','request_protocol','response_flags','reporter','response_code','grpc_response_status','total_request']
    b=gen_metric_all('istio_request_bytes_sum',ns, start, end,1)
    b.columns = ['source_workload', 'destination_workload','request_protocol','response_flags','reporter','response_code','grpc_response_status','istio_request_bytes_sum']
    c=gen_metric_all('istio_request_duration_milliseconds_sum',ns, start ,end,1)
    c.columns = ['source_workload', 'destination_workload','request_protocol','response_flags','reporter','response_code','grpc_response_status','istio_request_duration_milliseconds_sum']
    
    mergedData1 = pd.merge(a, b, on=['timestamp','source_workload', 'destination_workload','request_protocol','response_flags','reporter','response_code','grpc_response_status'], how='inner')
    mergedData1.to_csv('istio_request_1.csv', index=True)
    mergedData2 = pd.merge(mergedData1, c, on=['timestamp','source_workload', 'destination_workload','request_protocol','response_flags','reporter','response_code','grpc_response_status'], how='inner')


    mergedData2 = mergedData2.loc[:,~mergedData2.columns.duplicated()].copy()
    mergedData2.to_csv(csv_file, index=True)
    #mergedData2.to_csv('istio_request_v3.csv', index=True)




    '''#mergedData0=gen_metric('container_cpu_system_seconds_total',start,end,1)
    mergedData0=gen_metric('container_cpu_usage_seconds_total',ns,start,end,1)
    #mergedData0.to_csv('container_cpu_usage_seconds_total.csv', index=True)
    mergedData0.head(20)


    mergedData1=gen_metric('container_cpu_system_seconds_total',ns,start,end,1)
    #mergedData1.to_csv('container_cpu_system_seconds_total.csv', index=True)
    mergedData1.head(30)



    mergedData2=gen_metric('container_memory_working_set_bytes',ns,start,end,1)
    #mergedData2.to_csv('container_memory_working_set_bytes.csv', index=True)
    mergedData2.head(30)


    mergedData3=gen_metric('container_memory_rss',ns,start,end,1)
#   mergedData3.to_csv('container_memory_rss.csv', index=True)
    mergedData3.head(30)


    # Merge with explicit suffixes for overlapping columns
    mergedData10 = pd.merge(mergedData0, mergedData1,
                       on=['timestamp','instance','pod','container'],
                       how='inner')
                       #suffixes=('_cpu', '_mem1'))

    mergedData11 = pd.merge(mergedData10, mergedData2,
                       on=['timestamp','instance','pod','container'],
                       how='inner')
                       #suffixes=('', '_mem2'))

    mergedData12 = pd.merge(mergedData11, mergedData3,
                       on=['timestamp','instance','pod','container'],
                       how='inner')



    mergedData12.to_csv(csv_file, index=True)
    mergedData12.head(10)'''




def parse_args():
    parser = argparse.ArgumentParser(description="Communication for Pods to CSV.")
    parser.add_argument('--namespace', type=str, required=True, help='Kubernetes namespace')
    parser.add_argument('--start', type=str, required=True, help='Start time (ISO format, e.g., 2025-04-15T10:00:00Z)')
    parser.add_argument('--end', type=str, required=True, help='End time (ISO format, e.g., 2025-04-15T14:00:00Z)')
    parser.add_argument('--output', type=str, default='pods_communication.csv', help='Output CSV file path')
    return parser.parse_args()

def iso_to_utc(iso_string):
    return datetime.fromisoformat(iso_string.replace("Z", "+00:00"))

'''df = get_ms_comms_1s(
    prom, start, end,
    namespace="upm",
    window="[2m]",      # try "[1m]" if you want more reactive curves
    step="1s",
    include_protocol=False,
    bytes_metric="response",  # or "request" to use istio_request_bytes_sum
    round_counts=True
)'''



if __name__ == "__main__":
    args = parse_args()
    start_time = datetime.datetime.strptime(args.start, "%Y-%m-%d %H:%M:%S")
    end_time = datetime.datetime.strptime(args.end, "%Y-%m-%d %H:%M:%S")
    
    start_time= start_time.astimezone(timezone('UTC'))
    end_time= end_time.astimezone(timezone('UTC'))
    
    
    get_ms_comms_1s(
    prom, start_time, end_time,
    csv_file=args.output,
    namespace=args.namespace,
    window="[2m]",      # try "[1m]" if you want more reactive curves
    step="1s",
    include_protocol=False,
    bytes_metric="response",  # or "request" to use istio_request_bytes_sum
    round_counts=True    
    )
    
    collect_resource_consumption(
        ns=args.namespace,
        csv_file="raw_istio_metrics.csv",
        start=start_time,
        end=end_time
    )

    
