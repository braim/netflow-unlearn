# netflow-unlearning 

`Sigcom candidate for run in DGX Spark`

Leave-one-domain-out machine unlearning on four standardized NetFlow (NF-v3) datasets, using an MLP and a numerical-feature Transformer. For every forgotten dataset it compares:

- the untouched original model
- full retained-only retraining (the gold standard)
- plain retain-only fine-tuning (no forget access, no caches — the baseline every other method below must beat)
- the same fine-tuning given exactly as much time as SCRUB+R took (`retain_finetune_timed`), so that the two compare at equal cost
- amnesiac rollback + repair
- canonical SSD (Foster et al., AAAI 2024), plus an α sweep
- SCRUB+R (Kurmanji et al., NeurIPS 2023), plus a learning-rate sweep
- the proposed class-balanced Domain-Contrastive SSD (DC-SSD) and two ablations of it

Per-method results are also judged against explicit numeric privacy/utility audit tolerance bands (`evaluation.audit_verdicts`), not a single combined metric — a method can pass a privacy audit while failing a utility audit, or vice versa.

This package started as the notebook `Copy_for_exec_MLP_NumericalFeatureTransformer_Unlearning_2M.ipynb`. The notebook is still in the repo and explains the methods in more detail.

What has and has not been run on the real datasets is tracked in [EXPERIMENTS.md](EXPERIMENTS.md), with the command for each experiment.

## Install

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -e '.[kaggle,dev]'
```

On an Intel Mac, PyTorch has no wheels past 2.2.2, which predates NumPy 2.0 support; an unconstrained install can pull in a NumPy-2-only scipy/scikit-learn and fail at import with `module 'numpy' has no attribute 'long'`. If that happens, pin compatible versions: `.venv/bin/pip install 'numpy<2' 'scipy<1.13' 'scikit-learn<1.5'`. This is specific to Intel Macs; it does not affect Linux/DGX runs.

## Run

There are three presets (these were the notebook's `MODE` values):

| mode    | data                                   | notes                                             |
|---------|----------------------------------------|---------------------------------------------------|
| `smoke` | 4 tiny synthetic CSVs (temp dir)       | checks that the code runs (a few min on CPU), not a research result |
| `quick` | real datasets, 10k rows each           | 2 epochs, 1 seed, shortened schedules              |
| `full`  | real datasets, 2M-row cap each         | strict protocol, 3 seeds, all sweeps; expensive    |

```bash
netflow-unlearn run --mode smoke
```

```bash
netflow-unlearn run --mode full --data-dir datasets --output-dir artifacts/netflow_unlearning
```

The code looks in `--data-dir` first. If the files aren't there it downloads them from Kaggle, unless you pass `--no-kaggle`. Other useful flags: `--seeds`, `--methods`, `--sample-rows` (0 removes the cap), `--device {auto,cpu,cuda,mps}`, `--model-scale {paper,large}` (`paper`, the small published size, is the default; `large` has 46 times (MLP) and 141 times (Transformer) more weights and checks that findings do not depend on tiny models), `--dry-run`. See `netflow-unlearn run --help`. Before it starts, a run prints its model size and everything it leaves out.

Each run goes into a new timestamped folder, so existing results are never overwritten. To print the main tables of a run:

```bash
netflow-unlearn report artifacts/netflow_unlearning/run_YYYYMMDDTHHMMSSZ
```

### Extra measurements and controls

Seven optional stages extend a finished run. They read its saved models, write only to their own folder inside the run, and never change the main results. Two run automatically after `netflow-unlearn run`; the other five are off until you ask for them.

| name | question it answers | default | extra time* | look at first |
|---|---|---|---|---|
| `false-alarms` | How many attacks are caught when false alarms are held at 1% or 0.1%? | on | 15–30 min | `false_alarms/summary_aggregated.csv` |
| `retrain-noise` | Is a method further from retraining than two retrainings are from each other? | on | minutes | `retrain_noise/method_vs_noise.csv` |
| `sum-detector` | What does a detector cost that a network can leave exactly? | off | 0.5–1 h | `sum_detector/summary_aggregated.csv` |
| `separate-models` | Would one model per network do just as well? | off | minutes after the sequential stage, otherwise ~0.5 h per seed | `separate_models/summary_aggregated.csv` |
| `sisa` | What if the networks' own models vote together (SISA)? | off | minutes after `separate-models`, otherwise as long | `sisa/summary_aggregated.csv` |
| `weight-tests` | Why does dampening weights hurt the networks that stay? | off | 1–2 h | `weight_tests/weight_tests_aggregated.csv` |
| `random-deletion` | Is deleting a whole network harder than deleting as many random flows? | off | ~17 h | `random_deletion/whole_vs_control_aggregated.csv` |

\* Rough estimates for full mode on a DGX Spark, not measurements.

Add stages to a finished run at any time:

```bash
netflow-unlearn extras artifacts/netflow_unlearning/run_YYYYMMDDTHHMMSSZ weight-tests random-deletion
```

Or choose them up front with `netflow-unlearn run --mode full --extras all` (or `--extras none`). Repeating a command skips what is complete and continues what was interrupted. A stage that fails does not stop the others.

**`false-alarms`.** The cutoff is set on benign validation flows and measured on test flows. With `own@1%` every remaining network sets its own cutoff; `shared@1%` is one cutoff for all of them, and the only one possible for the deleted network. Rows also give false alerts per million benign flows, recall averaged over attack types, and recall on rare attacks (under 1% of a network's training attacks). Networks with too few benign flows to set or measure the rate (fewer than 10 expected alarms) are left out of the averages; this affects BoT-IoT, which has almost no benign flows. Per-attack results need an `Attack` column in the dataset.

**`retrain-noise`.** `times_natural_difference` divides a method's distance from retraining by the distance between two retrained models with different seeds. Around 1 or below means the method is as close as a second retraining would be. It needs at least two seeds, so quick mode skips it.

**`sum-detector`.** Builds a second kind of detector, whose training is a sum over networks. The flows of each network are added up in one table, and the detector is the solution of one linear system in the total. A network leaves by subtracting its table. Tables hold whole numbers, so what remains is bit for bit what the other networks alone would give; the stage builds it again from the flows and compares checksums (`departures.csv`). It runs on the CPU.

`summary_aggregated.csv` puts it next to the neural networks, on the same flows and with the same rules as `false-alarms`. `*_vs_mlp` and `*_vs_transformer` are differences from that neural network retrained without the same data. `unseen_attack_recall` covers only attack types that are missing from a network's own training flows, so only other networks could have taught them. The result to quote is `after-departure`; its settings were fixed on NF-v1 data before any NF-v3 flow was used. The two rows with other sizes show what the number of random units changes. `own-table-only` is each network alone, so it shows what sharing adds. `own-or-shared` raises an alarm if either finds a flow unusual, within one false-alarm budget; it has no usual cutoff, so no F1. `by_group.csv` has every possible set of networks, for more than one departure.

Two limits: a table is not anonymous, and whoever holds the total from before and after a departure can compute the table of the network that left.

**`separate-models`.** If every network had a model of its own, a network could leave by deleting it, and nothing would have to be unlearned. This stage shows where a shared model is worth its trouble. In the row `own-model-only`, every network is watched by a model trained on its own flows alone, with the same recipe and initial weights. The columns are those of `sum-detector`; `unseen_attack_recall` and `by_network_aggregated.csv` say the most. The models are read from `sequential/` if that stage has run, and trained here otherwise (`training.csv` says which).

**`sisa`.** SISA (Bourtoule et al., IEEE S&P 2021) trains one model on each shard of the data and lets the models vote. Here every network is a shard, so a network leaves by deleting its model and nothing is trained again. The models are those of `separate-models`. `sisa` averages their class probabilities and is the result to quote. `sisa-majority` needs most models to raise an alarm. In `sisa-any-alarm` one is enough, within one false-alarm budget that each network sets on its own benign flows; it has no usual cutoff, so no F1, and it is not part of the SISA paper. `sisa-all-networks` is the vote before a departure and `own-model-only` is no vote. The columns are those of `sum-detector`, and `by_group.csv` has every possible set of networks.

**`weight-tests`.** Runs on DC-SSD and on canonical SSD at the same threshold. `shuffled` dampens equally many weights, equally strongly, but randomly chosen ones. `protect_shared` leaves alone the chosen weights that matter most to the remaining networks; compare it with `protect_random`, which spares equally many random ones. `restore_layer` puts back one layer at a time. Always read recovered F1 next to `forgotten_js_from_retrained`: recovery that only undoes the deletion explains nothing.

**`random-deletion`.** Deletes the same number of flows, drawn from all networks, either freely (`random`) or with the network's class balance (`class-matched`). Each deletion has its own retrained model, and all are judged on the same test flows. The two measures are fixed in advance: distance from retraining in F1 and in membership-inference AUC. In the `extra_*` columns a positive value means that the whole network is harder. When single flows are deleted, similar flows of the same conversation usually stay in the training data; `--controls conversations` adds a control that deletes whole conversations instead.

### Sequential deletions (optional, off by default)

Tests deletion requests that arrive one after another. Add it to a finished run at any time; it reads the saved models and writes only to `<run>/sequential/`:

```bash
netflow-unlearn sequence artifacts/netflow_unlearning/run_YYYYMMDDTHHMMSSZ
```

Or run it straight after the main experiment with `netflow-unlearn run --mode full --sequential`. If the stage is interrupted, repeat the same `sequence` command and it continues from the last finished architecture/seed. The datasets must still be available, and the stage refuses to run if they changed.

Protocol: each method continues from its own previous model and never sees deleted data again; every step is compared with retraining from scratch on the remaining domains; earlier deletions are re-audited after each later one; four balanced orders are used for four domains; and each sequence is compared with deleting the same domains in one joint request. Fisher caches are recomputed at every step and counted as cost. Rollback also logs its repair updates here, so that a later deletion can undo them. SCRUB's teacher is the current model, not the original one.

By default it runs the main methods plus canonical SSD at DC-SSD's threshold, because the published α=10 usually selects nothing for whole-domain deletion. With only two similar-sized domains left, a threshold of 2 cannot select anything either, so canonical SSD and the no-contrast ablation do nothing at the last step; the `ssd_structural_noop` column marks this. Use `--sweeps` for every variant, `--methods` for specific ones, and `--depth 2` for shorter sequences.

| file | content |
|---|---|
| `step_metrics.csv` | utility, privacy, audit verdicts and cost after each deletion |
| `trajectory_summary.csv` | one row per sequence: knowledge erosion, forgetting reversal, total cost, first step that costs more than retraining |
| `forgetting_reversal.csv` | whether an earlier deletion came back later |
| `sequential_vs_joint.csv` | one by one versus all at once (positive penalty = one by one is worse) |
| `domain_metrics.csv` | per-domain scores behind the tables above |
| `*_aggregated.csv` | averaged over orders within a seed, then over seeds (95% t-intervals across seeds) |

Knowledge erosion and forgetting reversal follow Park et al. (CVPR 2026 Findings), using F1 and MIA AUC. The `excess_` and `_reversal` columns subtract the change seen in the retrained models, because a good model can do well on a deleted domain it never saw. Costs exclude the original training and the overhead of logging updates during it. MIA values here are point estimates without bootstrap intervals.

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
| `stage.py` | not in the notebook, like the next nine: shared parts of the optional stages |
| `false_alarms.py` | attacks caught at a fixed false-alarm rate |
| `retrain_noise.py` | differences between retrained models |
| `sum_detector.py` | a detector that a network can leave exactly |
| `separate_models.py` | one model per network instead of a shared one |
| `sisa.py` | the networks' own models vote together |
| `weight_tests.py` | why dampening weights hurts |
| `random_deletion.py` | whole-network deletion versus random deletions |
| `extras.py` | runs the seven stages above (`run_extras`) |
| `sequential.py` | deletions that arrive one after another (`run_sequential`) |
| `synthetic.py` | 10. Tiny synthetic domains for the smoke test |
| `presets.py` | 11. "Edit the run here" — smoke / quick / full configs |
| `cli.py` | 12–13. Run and inspect results |

## Tests

```bash
.venv/bin/python -m pytest
```

The tests run the full smoke pipeline and every optional stage. Among other things they check that the stages reproduce the main tables, that deleted data cannot influence a retrained model or a later step, that the random deletions match the network they stand in for, and that dampening changes exactly the selected weights on every device present (CPU, CUDA, Mac GPU). They take several minutes on a laptop CPU; the quick ones finish in seconds:

```bash
.venv/bin/python -m pytest -m "not slow"
```

## Interpretation

Accuracy on the forgotten domain does not need to drop to chance. What matters is how close the result is to retained-only retraining, together with retained-domain utility and membership-attack behaviour. The membership attacks are empirical audits, not guarantees. Smoke-mode numbers are never research findings. The notebook's "Interpretation reminder" section has the full caveats.
