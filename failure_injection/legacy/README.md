# Historical variants

These supplied files are preserved as reference implementations, not the
dedicated Train Ticket entry point.

- `injection.sh`: uses a `loadgenerator` deployment and the ns2 collector.
- `injection-train.sh` and `injection-ipto.sh`: identical runner versions with
  `uc1-loadgen` and the ipto collector.
- `injection-sock.sh`: uses the `load-test` deployment and the ipto collector.
- `event_by_start_end_ns.py`: identical to `events_by_start_end_ns.py`.
- `aggregate_results.py`, `aggregate_results-last.py`: historical aggregators with
  different labeling behavior; compare before use.
- `collect_metrics.py`: standalone alternative resource collector, not invoked by
  the dedicated Train Ticket runner.

These runners use relative paths for the shared collectors; relocating them
alone does not make them independently executable. Consult the parent README
and recover the original testbed configuration before using any variant.
