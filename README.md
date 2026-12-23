# netflow-unlearning 

`Sigcom candidate for run in DGX Spark`

Leave-one-domain-out machine unlearning on four standardized NetFlow (NF-v3) datasets, using an MLP and a numerical-feature Transformer. For every forgotten dataset it compares:

- the untouched original model
- full retained-only retraining (the gold standard)
- amnesiac rollback + repair
- canonical SSD (Foster et al., AAAI 2024), plus an α sweep
- SCRUB+R (Kurmanji et al., NeurIPS 2023), plus a learning-rate sweep
- the proposed class-balanced Domain-Contrastive SSD (DC-SSD) and two ablations of it

This package started as the notebook `Copy_for_exec_MLP_NumericalFeatureTransformer_Unlearning_2M.ipynb`. The notebook is still in the repo and explains the methods in more detail.

## Install

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -e '.[kaggle,dev]'
```

## Run

There are three presets (these were the notebook's `MODE` values):

| mode    | data                                   | notes                                             |
|---------|----------------------------------------|---------------------------------------------------|
| `smoke` | 4 tiny synthetic CSVs (temp dir)       | checks that the code runs (~1 min on CPU), not a research result |
| `quick` | real datasets, 10k rows each           | 2 epochs, 1 seed, shortened schedules              |
| `full`  | real datasets, 2M-row cap each         | strict protocol, 3 seeds, all sweeps; expensive    |

```bash
netflow-unlearn run --mode smoke
```

```bash
netflow-unlearn run --mode full --data-dir datasets --output-dir artifacts/netflow_unlearning
```

The code looks in `--data-dir` first. If the files aren't there it downloads them from Kaggle, unless you pass `--no-kaggle`. Other useful flags: `--seeds`, `--methods`, `--sample-rows` (0 removes the cap), `--device {auto,cpu,cuda,mps}`, `--dry-run`. See `netflow-unlearn run --help`.

Each run goes into a new timestamped folder, so existing results are never overwritten. To print the main tables of a run:

```bash
netflow-unlearn report artifacts/netflow_unlearning/run_YYYYMMDDTHHMMSSZ
```

### JSON configs

You can save a preset to a JSON file, edit it, and run from the file:

```bash
netflow-unlearn config --mode full my_config.json
```

```bash
netflow-unlearn run --config my_config.json
```

Relative dataset and output paths in a config file are resolved relative to that file's location.

### From Python

```python
from netflow_unlearning import make_config, run_experiment

config = make_config("quick", data_dir="datasets", output_dir="artifacts/quick")
result_dir = run_experiment(config)
```

## Layout

| module | notebook section |
|---|---|
| `config.py` | 2. Experiment configuration types (+ fixed 47-feature schema) |
| `data.py` | 3. Data loading, labels, features, provenance, splits |
| `models.py` | 4. MLP and numerical-feature Transformer |
| `training.py` | 5. Pooled multi-domain training and update logging |
| `unlearning.py` | 6. Rollback, canonical SSD, DC-SSD (+ ablations), SCRUB+R |
| `evaluation.py` | 7. Utility, counterfactual similarity, membership audits |
| `resources.py` | 8. Resource monitoring |
| `experiment.py` | 9. Full leave-one-domain-out orchestration (`run_experiment`) |
| `synthetic.py` | 10. Tiny synthetic domains for the smoke test |
| `presets.py` | 11. "Edit the run here" — smoke / quick / full configs |
| `cli.py` | 12–13. Run and inspect results |

## Tests

```bash
.venv/bin/python -m pytest
```

The tests check that all three presets build valid configs, and run the full smoke pipeline once through the CLI.

## Interpretation

Accuracy on the forgotten domain does not need to drop to chance. What matters is how close the result is to retained-only retraining, together with retained-domain utility and membership-attack behaviour. The membership attacks are empirical audits, not guarantees. Smoke-mode numbers are never research findings. The notebook's "Interpretation reminder" section has the full caveats.
