# Failure injection and experimentation

This optional research module extends muS-RTKG with controlled fault injection,
workload orchestration, runtime telemetry collection, and dataset aggregation.
The existing RTKG generation, RCA, visualization and Temporal Graph-RAG modules
are unchanged.

## Directory guide

| Path | Purpose |
| --- | --- |
| [train_ticket/](train_ticket/) | Dedicated Train Ticket experimental pipeline |
| [online_boutique/](online_boutique/) | Dedicated Online Boutique experimental pipeline |
| [legacy/](legacy/) | Historical runner and aggregation variants retained for reproducibility |
| [requirements.txt](requirements.txt) | Python dependencies for this module |

## Online Boutique workflow

The Online Boutique example supports controlled failure injection,
workload orchestration, HTTP/gRPC communication monitoring,
resource metrics, Kubernetes events, and dataset aggregation.

- Entry point: \`online_boutique/injection-online-boutique.sh\`
- Communication collector: \`communication_by_start_end_ns2.py\`
- Documentation: [Online Boutique example](online_boutique/README.md)

## Train Ticket workflow

The recovered Train Ticket entry point is
[`injection-train-ticket.sh`](train_ticket/injection-train-ticket.sh). It discovers
deployments, selects an application container, scales the Locust workload
generator, injects a selected fault, and retrospectively collects runtime data.
It repeats this process for each selected target/fault combination.

| Fault | Implementation |
| --- | --- |
| CPU hog (`cpu`) | CPU pressure using stress-ng |
| Memory stress (`mem`) | Memory allocation pressure using stress-ng (a simulated memory-failure scenario, not a genuine progressive memory leak) |
| Packet loss (`net_loss`) | Linux traffic control/netem |
| Network delay (`net_delay`) | Linux traffic control/netem |

```mermaid
flowchart TD
    A["Train Ticket experiment runner"] --> B["Kubernetes test deployment + Locust workload"]
    B --> C["Baseline, fault, and observation phases"]
    C --> D["Prometheus/cAdvisor resources"]
    C --> E["Istio communications"]
    C --> F["Kubernetes events"]
    C --> G["Run metadata"]
    D --> H["Dataset aggregation"]
    E --> H
    F --> H
    G --> H
    H --> I["Existing RTKG generation module"]
```

## Prerequisites and safeguards

Use only a dedicated, authorized non-production Kubernetes research cluster.
The original scripts deliberately induce resource and network failures; do
not run them against a production system. Review the current kubectl context,
the target namespace, resource limits, load generator, and cleanup procedures
before starting any experiment.

- Linux with Bash, GNU date, kubectl and Python 3.
- Train Ticket deployments labeled `app=<deployment-name>`, with matching
  running pods and an application container containing both stress-ng and tc.
- A configured Locust load-generator deployment. Historical defaults are
  namespace `train-ticket`, deployment `ts-locust-loadgenerator`, and container
  `locust`.
- Prometheus/cAdvisor and Istio metrics available locally at
  `http://localhost:9090` (the collectors' historical endpoint).
- Kubernetes API access to list pods, deployments and events; the runner also
  needs appropriate permissions for scaling and exec, and network experiments
  require the applicable network capabilities in the designated test container.
- Install the Python dependencies in a dedicated virtual environment.

```bash
cd failure_injection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd train_ticket
bash -n injection-train-ticket.sh
kubectl config current-context
kubectl get deployments -n train-ticket
```

The runner uses relative paths, so launch it from `train_ticket/`. After
verifying that the cluster and deployment are intentionally designated for
fault-injection experiments, launch the interactive entry point:

```bash
bash injection-train-ticket.sh
```

It prompts for namespace, workload settings, experiment duration, time before
fault injection, fault duration, target deployments and fault types.
The configured user count is recorded in metadata; check the actual Locust
configuration separately because the runner does not set that count.

## File roles and output contract

| Script | Function |
| --- | --- |
| `injection-train-ticket.sh` | Main interactive orchestration |
| `resources_by_start_end_ns.py` | CPU, memory, network telemetry and wide-format resource CSV |
| `communication_by_start_end_ns.py` | Original primary raw Istio collector |
| `communication_by_start_end_ipto.py` | Derived communication KPIs; fallback only when the primary file is absent |
| `communication_by_start_end_ns2.py` | Derived communication KPIs, including gRPC success accounting |
| `events_by_start_end_ns.py` | Kubernetes events within a time window |
| `aggregation.py` | Automatic per-batch aggregation |
| `aggergationV2-train-ticket.py` | Optional Train Ticket-specific aggregation across batches; original filename retained |

The original runner stores each run as:

```text
results/train-ticket/exp_<ID>/<service>/<anomaly>/<RUN_TS>/
    params.csv
    pod_resource_consumption.csv
    pod_resource_baro.csv
    pod_communication.csv
    pod_events.csv
```

It also writes `results/train-ticket/exp_<ID>/experiment/experiment_summary.txt`.
The metadata includes experiment/run IDs, namespace, target service/pod/container,
image, anomaly, load configuration, timestamps and anomaly parameters.

The aggregation scripts produce the three CSV families expected by the existing
RTKG generation pipeline, when the corresponding input data are available:

- `aggregated_pod_resource_consumption.csv`
- `aggregated_pod_communication.csv`
- `aggregated_pod_events.csv`

For separate post-processing of recovered Train Ticket experiments, the specialized
aggregator can be invoked from the `train_ticket/` directory:

```bash
python3 aggergationV2-train-ticket.py --results_root results/train-ticket --output_dir train_ticket_processed
```

Keep these outputs separate from existing repository datasets until their
schema, timestamp conventions, labeling, and compatibility have been checked.

## Provenance and known limitations

The original runner explicitly invokes the primary raw communication collector
and `aggregation.py`. The two advanced Istio collectors produce request/success/error
counts and ratios, request rate, throughput, and average/p50/p90/p99 latency.
The original Train Ticket script does not invoke `ns2.py` or the V2 aggregator;
their historical use in the final dataset requires confirmation from saved
run metadata, CSV headers, or execution records. Do not silently substitute one
collector or aggregator for another.

- The fallback is triggered by absence of the primary file, not execution failure.
- The two advanced collectors differ in gRPC accounting; `ipto.py` uses HTTP
  successes only, while `ns2.py` combines HTTP and gRPC successes.
- The raw primary collector does not provide the full derived KPI schema.
- The base aggregator shifts both failure-window bounds by 15 seconds. The
  specialized V2 version shifts only the start and excludes post-fault rows.
  These are distinct labeling policies; record which policy is used.
- V2 normalizes parsed timestamps to UTC, but historical unzoned local timestamps
  must be interpreted consistently; assuming UTC is not equivalent to converting
  from an unknown local timezone.
- Deployment-name mapping depends on the live deployment inventory; fallback
  mapping can misclassify names. Verify it against the experiment's deployment
  inventory, especially in offline post-processing.
- The resource collector applies a rate to memory-gauge metrics. This is not
  memory consumption in bytes; review this before using new measurements.
- Failed fault commands or incomplete collectors can leave metadata and partial
  datasets. Validate fault success and data completeness before labeling.
- Network cleanup is not guaranteed after interruption; verify the test
  environment is restored. The runner scales the workload generator to one
  replica after a run rather than restoring its previous replica count.
- Historical files use hard-coded local endpoints and metric windows.
  One-second query steps are not evidence of one-second native scrape intervals.
- Dependency requirements are inferred from imports, not a recovered lockfile.

Original executable logic and filenames are preserved. Obsolete commented-out
non-local Prometheus endpoints were removed only from the public-ready copies.
The archived versions are retained for comparison, not recommended as the
Train Ticket entry point. All scripts passed static Bash/Python syntax checks;
no fault injection, live data collection, or end-to-end Kubernetes validation
was performed for this packaging step.

## Integration with muS-RTKG

This directory is an additive component. The three existing core analytics
components and their example datasets remain untouched. Link this README from
the repository root README when integrating the module.
