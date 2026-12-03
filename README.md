# AI workload scheduling and battery sizing for demand response

Experiments on the storage needed to complete a fixed amount of computing
and deliver a fixed reduction in grid imports. The reference tables cover
offline equipment sizing, three call times and a four-week rolling replay.
Electrical loads and deadlines are modeled; the runtime and allocation
records come from a production cluster.

## Inspect the results

From the repository directory, run `python experiment.py summary`. This reads
the supplied CSVs and uses only the Python standard library. Energy and power in
the result tables are normalized, not facility meter readings.

## Reproduce

Use Python 3.12 and install `python -m pip install -r requirements.txt`.
Obtain **pai_task_table.tar.gz** from the
[Alibaba GPU2020 trace](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020).
Keep the archive compressed. The input builder checks its SHA-256 against
`design.json`. The repository does not redistribute the third-party trace
or job-level records. See [Weng et al., NSDI 2022](https://www.usenix.org/conference/nsdi22/presentation/weng)
for data provenance.

```text
python experiment.py init run --trace /path/to/pai_task_table.tar.gz
cd run
python -m unittest discover -s tests
python scripts/prepare_phase109.py
python scripts/run_phase117_rolling.py calibrate --out rolling
python scripts/run_phase117_rolling.py evaluate --out rolling
python scripts/audit_phase117_rolling.py rolling
cd ..
python experiment.py check-grid run
```

The work directory must not already exist. To run only the analytical tests,
omit `--trace` when initializing and skip the data-dependent steps.
`check-grid` independently solves a week-5 case and checks its classification
and energy requirements. Add `--full` to recompute all 1,134 configurations.
Compare `run/rolling/rolling_scores.csv` and `offline.csv` to the released
tables of the same names. To reproduce the individual task-movement experiment,
run `python scripts/run_phase116_moves.py freeze --out moves` followed by
`python scripts/run_phase116_moves.py score --out moves` from inside `run`.
Generated task-level ledgers stay in the local work directory.

## Interpreting the comparisons

In the primary feasible grid, joint sizing reduced energy capacity by a
median of 18.2% relative to rigid execution. Across the three call times,
167 of 183 gaps between the scheduling rule and joint sizing closed without
increasing work during calls. The other 16 were parameter variants in two
week-and-timing settings. With one fixed battery, the two chronological
rules delivered the required service in four and three of the four weeks,
respectively. Rigid execution with offline optimal battery dispatch also
fit the same battery in each week. The rolling comparison tests operation
at fixed capacity, not realized investment savings.
