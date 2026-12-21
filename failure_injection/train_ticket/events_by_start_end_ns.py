import os
import csv
from datetime import datetime
from kubernetes import client, config
import pytz
import datetime
from pytz import timezone
import argparse

CSV_HEADERS = ['timestamp', 'event_type', 'pod_name', 'reason', 'message']

def ensure_csv_file(file_path):
    if not os.path.exists(file_path):
        with open(file_path, mode='w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=CSV_HEADERS)
            writer.writeheader()

def log_event_to_csv(file_path, data):
    with open(file_path, mode='a', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=CSV_HEADERS)
        writer.writerow(data)

def parse_kube_event_time(event_obj):
    return event_obj.first_timestamp or event_obj.last_timestamp

def collect_filtered_pod_events(namespace: str, csv_file: str, start_time: datetime, end_time: datetime):
    config.load_kube_config()  # or load_incluster_config()
    v1 = client.CoreV1Api()

    ensure_csv_file(csv_file)

    print(f"Fetching events in namespace '{namespace}' between {start_time} and {end_time}")

    events = v1.list_namespaced_event(namespace=namespace).items

    for event in events:
        #if event.involved_object.kind != "Pod":
        #    continue

        # Optional: filter for only 'Warning' events
        # if event.type != "Warning":
        #     continue

        event_time = parse_kube_event_time(event)
        if event_time is None:
            continue

        if not event_time.tzinfo:
            event_time = event_time.replace(tzinfo=pytz.UTC)

        if not (start_time <= event_time <= end_time):
            continue

        log_data = {
            'timestamp': event_time.isoformat(),
            'event_type': event.type,
            'pod_name': event.involved_object.name,
            'reason': event.reason,
            'message': event.message
        }

        log_event_to_csv(csv_file, log_data)
        print(f"[{log_data['timestamp']}] {log_data['event_type']} - {log_data['pod_name']} - {log_data['reason']}: {log_data['message']}")

'''if __name__ == "__main__":
    # 🔧 Customize this
    namespace = "upm"
    csv_file_path = "filtered_pod_events.csv"

    # ⏱ Define your time window
  
    start="2025-04-15 19:00:00" 
    end="2025-04-15 19:10:00"

    start_time = datetime.datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
    end_time = datetime.datetime.strptime(end, "%Y-%m-%d %H:%M:%S")
    
    start_time= start_time.astimezone(timezone('UTC'))
    end_time= end_time.astimezone(timezone('UTC'))


    #start_time = datetime(2025, 4, 15, 19, 30, 0, tzinfo=pytz.CET)
    #end_time   = datetime(2025, 4, 15, 19, 59, 0, tzinfo=pytz.CET)

    collect_filtered_pod_events(namespace, csv_file_path, start_time, end_time)'''

def parse_args():
    parser = argparse.ArgumentParser(description="Filter Kubernetes pod events by time range and log to CSV.")
    parser.add_argument('--namespace', type=str, required=True, help='Kubernetes namespace')
    parser.add_argument('--start', type=str, required=True, help='Start time (ISO format, e.g., 2025-04-15T10:00:00Z)')
    parser.add_argument('--end', type=str, required=True, help='End time (ISO format, e.g., 2025-04-15T14:00:00Z)')
    parser.add_argument('--output', type=str, default='filtered_pod_events.csv', help='Output CSV file path')
    return parser.parse_args()

def iso_to_utc(iso_string):
    return datetime.fromisoformat(iso_string.replace("Z", "+00:00"))

if __name__ == "__main__":
    args = parse_args()
    start_time = datetime.datetime.strptime(args.start, "%Y-%m-%d %H:%M:%S")
    end_time = datetime.datetime.strptime(args.end, "%Y-%m-%d %H:%M:%S")
    
    start_time= start_time.astimezone(timezone('UTC'))
    end_time= end_time.astimezone(timezone('UTC'))
    
    collect_filtered_pod_events(
        namespace=args.namespace,
        csv_file=args.output,
        start_time=start_time,
        end_time=end_time

    )    
