# Online Boutique failure-injection example

This example provides the original Online Boutique experiment runner, its
telemetry collectors and dataset aggregation pipeline as a self-contained
module within muS-RTKG. It complements the
[Train Ticket example](../train_ticket/) and shares the
[Python requirements](../requirements.txt).

## Experiment architecture

```mermaid
flowchart TD
    A["Online Boutique experiment runner"] --> B["Kubernetes test deployment + loadgenerator"]
    B --> C["Baseline, fault and recovery observations"]
    C --> D["Prometheus/cAdvisor resources"]
    C --> E["Istio HTTP/gRPC communication"]
    C --> F["Kubernetes events"]
    C --> G["Experiment metadata"]
    D --> H["Dataset aggregation"]
    E --> H
    F --> H
    G --> H
    H --> I["Existing RTKG generation module"]
```

The runner discovers Kubernetes deployments in the selected namespace and
iterates over the selected target-service/fault pairs. The four original
fault types are CPU Hog (stress-ng CPU pressure), Memory Stress (stress-ng
memory allocation), Packet Loss and Network Delay (Linux tc/netem).

## Files

| Script | Purpose |
| --- | --- |
| `injection-online-boutique.sh` | Main interactive entry point, copied from the original `injection.sh` |
| `resources_by_start_end_ns.py` | Resource telemetry and wide-format resource CSV |
| `communication_by_start_end_ns2.py` | Derived Istio communication KPIs for HTTP and gRPC |
| `events_by_start_end_ns.py` | Kubernetes events from the selected time window |
| `aggregation.py` | Per-experiment aggregation and ground-truth annotations |

The entry point directly invokes the four Python scripts above. The
`ns2` communication collector is particularly relevant to Online Boutique:
it combines HTTP and gRPC success rates, unlike the HTTP-only success
accounting in the `ipto` variant. It reports request rate, success/error
counts and ratios, throughput, and average/p50/p90/p99 latency.

## Prerequisites

Run controlled failures only on an authorized, isolated non-production
Kubernetes research cluster. Confirm the kubectl context, target namespace,
workload setup, resource bounds, and cleanup procedures before running.

- Linux, Bash, GNU date, kubectl and Python 3.
- An existing Online Boutique (Google microservices-demo) test deployment.
- A `loadgenerator` deployment in the selected namespace.
- Application pod labels matching `app=<deployment-name>`.
- Relevant experimental application containers equipped with stress-ng and tc;
  network experiments require the applicable network capabilities.
- Prometheus/cAdvisor and Istio telemetry accessible at
  `http://localhost:9090` (the historical endpoint in the collectors).
- Kubernetes API permissions to discover deployments, get pods and events,
  and scale/exec only within the designated test environment.

Install the module's shared dependencies and enter the example directory:

```bash
cd failure_injection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd online_boutique
bash -n injection-online-boutique.sh
kubectl config current-context
```

The namespace is selected interactively; the historical runner gives
`online-boutique` as one example. Verify the actual namespace and deployment
names in your test cluster. Do not select the load generator as a fault target.
The runner expects the Python scripts in the current directory and does not
install or modify the testbed images.

After independently verifying those prerequisites and safeguards, launch
the interactive runner from this directory:

```bash
bash injection-online-boutique.sh
```

The runner prompts for namespace, load duration, wait-before-injection time,
fault duration, load-generator replicas, target deployments and fault types.
It records 100 users per replica as an assumption; verify that value against
the real load-generator configuration.

## Results and RTKG integration

```text
results/<namespace>/exp_<ID>/
    <service>/<anomaly>/<RUN_TS>/
        params.csv
        pod_resource_consumption.csv
        pod_resource_baro.csv
        pod_communication.csv
        pod_events.csv
    experiment/experiment_summary.txt
    aggregated_pod_resource_consumption.csv
    aggregated_pod_communication.csv
    aggregated_pod_events.csv
```

The three aggregated CSV families follow the expected inputs of
[RTKG generation](../../rtkg_generation/README.md).
Verify schema, timestamps, data completeness and achieved fault status before
using them for graph generation, RCA training or evaluation. Keep the new
outputs separate from existing example datasets until validated.

The communication collector also writes raw intermediate Istio files
(`istio_request_1.csv` and `raw_istio_metrics.csv`) into the current directory.
These are not the final labeled communication dataset.

## Recovered evidence and limitations

A supplied intermediate CSV contains 18,990 rows of Online Boutique
communication data, with 11 distinct workload names, including frontend,
checkoutservice, cartservice, recommendationservice and loadgenerator,
and both HTTP and gRPC traffic. Its headers match the raw request/byte
merge performed by the communication collectors. This supports the testbed
identification, but does not independently prove which runner was executed
or which fault labels were assigned. The raw CSV is not included in this
example module.

The newly supplied runner, resource collector and events collector are
identical to their previously supplied versions. The runner was renamed in
this folder for clarity; executable code and arguments have not been changed.
Only obsolete commented-out non-local Prometheus endpoints were removed
from the public-ready copies.

The historical implementation has the following known limitations:

- It assumes the selected pod belongs to the deployment and uses kubectl's
  default container selection. Verify the chosen pod/container and tools.
- It does not configure actual users per load-generator replica, despite
  recording a fixed value of 100.
- It scales the workload generator to one replica afterward rather than
  restoring the previous replica count. Interrupted network experiments
  may require manual cleanup on the isolated test system.
- Fault-command errors may still yield experiment metadata. Validate actual
  fault success and the presence of all expected CSVs.
- Memory Stress simulates allocation pressure, not a genuine progressive leak.
- The resource collector applies rate() to memory gauges; this is not absolute
  memory consumption. Review this before new experiments.
- Derived communication metrics use a two-minute rate window with one-second
  query steps; the query step is not the native scrape interval.
- The original aggregator shifts both failure-window bounds by 15 seconds.
  Record this labeling convention and verify local/UTC timestamp handling.
- The collectors expect the historical metric labels and Prometheus endpoint;
  they may need adaptation to another monitoring configuration.

All five scripts passed static Bash/Python syntax checks. No live Kubernetes
fault injection, load generation, monitoring or end-to-end testing was
performed during packaging.
