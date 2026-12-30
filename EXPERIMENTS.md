# Experiment checklist

**Rule: an experiment is done only when its result file exists.**
"Built" means the code is there and tested. "Run" means it finished on the real datasets. These are two different things.

Check the "Run" column against your files at any time, here or on the DGX, from the project folder:

```bash
grep -E '^[a-z0-9-]+  +artifacts/' EXPERIMENTS.md | while read -r name file; do if [ -e "$file" ]; then echo "run      $name"; else echo "NOT RUN  $name"; fi; done
```

## Status on 30 December 2026

| Experiment | Question it answers | Built | Run |
|---|---|---|---|
| Main comparison, small models, at 250K, 1M and 2M rows | Do the methods match retraining? | yes | **yes** |
| Fine-tuning, plain and with SCRUB-R's time budget | Does any method beat the simplest one? | yes | **yes**, 2M |
| False alarms | How many attacks are caught at 1% and 0.1% false alarms? | yes | **yes**, 2M |
| Retraining against retraining | How far apart are two retrained models? | yes | **yes**, 2M |
| Weight tests | Why does shrinking weights hurt? | yes | **yes**, 2M |
| Whole network against random flows | Is losing a whole network different? | yes | **yes**, 2M |
| Three departures in a row | Do errors and costs build up? | yes | **yes**, 2M |
| A. Short retraining (1, 2 and 5 epochs) | Is a much shorter retraining good enough? | yes | **no** |
| B. Conversation control | Does random deletion only look easy because near-copies stay behind? | yes | **no** |
| C. Five new data splits | Do the findings hold on other splits? | yes | **no** |
| Large models | Do the methods fail only because the models are tiny? | yes | **no** |
| D. Sums detector | Can a detector be built so that a network can leave exactly? | yes | **no** |
| E. One model per network | Why share data at all? | yes | **no** |

Everything marked "yes" under "Run" used the small models (16,994 and 8,770 weights) and one data split.

## Proof files

One line per experiment. The file exists only if the experiment finished. The command above reads this list.

```text
main-250k              artifacts/full_250K/run_20261202T013041Z/completed.json
main-1m                artifacts/full_1M/run_20261201T125217Z/completed.json
main-2m                artifacts/netflow_unlearning/V2_2M/completed.json
fine-tuning            artifacts/netflow_unlearning/V2_2M/numerical_feature_transformer/seed_2026/forget_NF-CSE-CIC-IDS2018/retain_finetune_timed.pt
false-alarms           artifacts/netflow_unlearning/V2_2M/false_alarms/completed.json
retraining-noise       artifacts/netflow_unlearning/V2_2M/retrain_noise/completed.json
weight-tests           artifacts/netflow_unlearning/V2_2M/weight_tests/completed.json
random-deletion        artifacts/netflow_unlearning/V2_2M/random_deletion/mlp/seed_2026/class-matched_as_NF-CSE-CIC-IDS2018/done.json
three-departures       artifacts/netflow_unlearning/V2_2M/sequential/completed.json
a-short-1-epoch        artifacts/netflow_unlearning/V2_2M_short1/completed.json
a-short-2-epochs       artifacts/netflow_unlearning/V2_2M_short2/completed.json
a-short-5-epochs       artifacts/netflow_unlearning/V2_2M_short5/completed.json
b-conversations        artifacts/netflow_unlearning/V2_2M/random_deletion/numerical_feature_transformer/seed_2026/conversations_as_NF-CSE-CIC-IDS2018/done.json
c-split-1              artifacts/netflow_unlearning/split_1/completed.json
c-split-2              artifacts/netflow_unlearning/split_2/completed.json
c-split-3              artifacts/netflow_unlearning/split_3/completed.json
c-split-4              artifacts/netflow_unlearning/split_4/completed.json
c-split-5              artifacts/netflow_unlearning/split_5/completed.json
large-models           artifacts/netflow_unlearning/large_250K/completed.json
d-sums-detector        artifacts/netflow_unlearning/V2_2M/sum_detector/completed.json
d-sums-split-1         artifacts/netflow_unlearning/split_1/sum_detector/completed.json
d-sums-split-2         artifacts/netflow_unlearning/split_2/sum_detector/completed.json
d-sums-split-3         artifacts/netflow_unlearning/split_3/sum_detector/completed.json
d-sums-split-4         artifacts/netflow_unlearning/split_4/sum_detector/completed.json
d-sums-split-5         artifacts/netflow_unlearning/split_5/sum_detector/completed.json
d-sums-large           artifacts/netflow_unlearning/large_250K/sum_detector/completed.json
e-separate-models      artifacts/netflow_unlearning/V2_2M/separate_models/completed.json
e-separate-split-1     artifacts/netflow_unlearning/split_1/separate_models/completed.json
e-separate-split-2     artifacts/netflow_unlearning/split_2/separate_models/completed.json
e-separate-split-3     artifacts/netflow_unlearning/split_3/separate_models/completed.json
e-separate-split-4     artifacts/netflow_unlearning/split_4/separate_models/completed.json
e-separate-split-5     artifacts/netflow_unlearning/split_5/separate_models/completed.json
```

## Run everything that has not run

One command, on the DGX, in the project folder, inside `tmux`. About 50 hours (an estimate):

```bash
bash run_missing.sh
```

- It runs D, E, A, B, the large models and C, one after another, with exactly the commands below. The short ones that decide the paper's claims come first.
- If it stops, start it again. It skips what is finished and repeats only what is not.
- It says "ALL DONE" only if every result file exists.
- After every experiment it packs all tables into `results_for_mac.tgz` (no models, so it stays small).

**What happens to old results:** nothing is deleted.

| Part | Old results |
|---|---|
| D, E | Not touched. Two new folders inside `V2_2M`. |
| A, large models, C | Not touched. A new folder for each run, and small settings files (`short_1.json`, `split_1.json`, ...) in the project folder. A run refuses to start in a folder that exists. |
| B | The four tables in `V2_2M/random_deletion` get extra rows. The old rows stay the same, and the old tables are kept in `random_deletion/old_tables`. |

Stop adding experiments around 15 January 2027.

## The same commands one by one

Only needed to run a single experiment by hand. Never next to another run, so that the timings stay valid. If a main run (A, C or the large models) is interrupted, move its unfinished folder away and repeat the command.

### D. Sums detector, about 0.5 to 1 hour

```bash
netflow-unlearn extras artifacts/netflow_unlearning/V2_2M sum-detector
```

- **Runs:** the sums detector for the finished 2M run: 3 random draws, all four departures, three sizes, every possible group of networks, next to the original and retrained small models.
- **Leaves out:** the other splits and the large models ("D and E on the new runs" below), and the approximate methods. Those are in `V2_2M/false_alarms/summary_aggregated.csv`, measured with the same rules.
- **Reading it** (fixed on 30 December, before any result): look at the row `after-departure`.
  - *Pass:* F1 and attacks caught at 1% false alarms are both at most 0.02 below retraining, for the MLP and for the Transformer.
  - *Half pass:* this holds only against the MLP. Then exact leaving has a price, and the paper says how much.
  - *Fail:* it holds against neither. Then use one model per network instead.
  - If `own-table-only` is just as good, sharing adds nothing. Report that too.

### E. One model per network, a few minutes

```bash
netflow-unlearn extras artifacts/netflow_unlearning/V2_2M separate-models
```

- **Runs:** each network's own small model next to the shared ones, both model types, 3 seeds. Nothing is trained: the three-departure stage has already saved these 24 models.
- **Leaves out:** the other splits ("D and E on the new runs" below), the large models, and pairs of networks.
- **Reading it:** compare `own-model-only` with `original`. The F1 values already known say that sharing helps only CIC. There, 86% of the test attacks are SSH password guessing, which CIC's own training part does not contain. If the shared models catch far more in `unseen_attack_recall_at_1%`, that is the reason to share data. It is one attack type in one split, so the new splits must confirm it.

### A. Short retraining, about 5 hours

```bash
for e in 1 2 5; do
  netflow-unlearn config short_$e.json --mode full --data-dir datasets --methods rollback_repair --ssd-alpha-sweep --scrub-lr-sweep &&
  python -c "import json; f='short_$e.json'; c=json.load(open(f)); c['training']['epochs']=$e; json.dump(c,open(f,'w'),indent=2)" &&
  netflow-unlearn run --config short_$e.json --run-dir artifacts/netflow_unlearning/V2_2M_short$e
done
```

- **Runs:** training and retraining with 1, 2 and 5 epochs, both small models, 3 seeds, false alarms, retraining against retraining. Rollback is included only because a run needs at least one method.
- **Leaves out:** every other method, weight tests, random deletion, departures in a row, large models.
- **Reading it:** compare the retrained rows with the 20-epoch ones in `V2_2M`.

### B. Conversation control, about 9 hours

Without the first command, the control is skipped with only a short "already complete" note. `run_missing.sh` does this step itself and also keeps a copy of the old tables.

```bash
cd artifacts/netflow_unlearning/V2_2M/random_deletion && mv completed.json completed_first.json && mv settings.json settings_first.json && cd -
```

```bash
netflow-unlearn extras artifacts/netflow_unlearning/V2_2M random-deletion --controls random class-matched conversations
```

- **Runs:** only the new control. The two finished controls are kept, not repeated.
- **Leaves out:** everything else.
- **Reading it:** if the untouched model still looks retrained after whole conversations are deleted, the finding stands. If not, narrow the claim.

### Large models, about 5 to 8 hours

```bash
netflow-unlearn run --mode full --model-scale large --sample-rows 250000 --data-dir datasets --methods retain_finetune retain_finetune_timed ssd_canonical dc_ssd scrub_r --ssd-alpha-sweep 2 --scrub-lr-sweep --run-dir artifacts/netflow_unlearning/large_250K
```

- **Runs:** both large models (775,682 and 1,235,970 weights) at 250K rows, 3 seeds, five methods plus SSD at threshold 2, false alarms, retraining against retraining. Compare with the small 250K run, which has the same split, seeds and training settings.
- **Leaves out:** 2M rows, rollback, the two DC-SSD ablations, the other sweeps, weight tests, random deletion, departures in a row.
- **Reading it:** first check that the large models work before any deletion (F1 near the small ones: about 0.82 for the MLP and 0.87 for the Transformer). If the methods still fall short of retraining, the claim holds at both sizes. If they catch up, limit the claim to small models.

### C. Five new data splits, about 25 hours

```bash
for s in 1 2 3 4 5; do
  netflow-unlearn config split_$s.json --mode full --data-dir datasets --methods retain_finetune retain_finetune_timed ssd_canonical dc_ssd scrub_r --ssd-alpha-sweep 2 --scrub-lr-sweep &&
  python -c "import json; f='split_$s.json'; c=json.load(open(f)); c['data']['seed']=$s; c['training']['seeds']=[$s]; c['data']['strict_protocol']=c['training']['strict_unlearning_protocol']=False; json.dump(c,open(f,'w'),indent=2)" &&
  netflow-unlearn run --config split_$s.json --run-dir artifacts/netflow_unlearning/split_$s
done
```

- **Runs:** five splits with one training seed each, small models, 2M rows, five methods plus SSD at threshold 2, and false alarms.
- **Leaves out:** rollback, the two DC-SSD ablations, the other sweeps, retraining against retraining (it needs two seeds), weight tests, random deletion, departures in a row, large models.
- **Reading it:** keep only the claims that hold on most splits.

### D and E on the new runs

After C and the large models. `run_missing.sh` includes this. About 45 minutes for each split:

```bash
for s in 1 2 3 4 5; do netflow-unlearn extras artifacts/netflow_unlearning/split_$s sum-detector separate-models; done
```

About 20 minutes:

```bash
netflow-unlearn extras artifacts/netflow_unlearning/large_250K sum-detector
```

## Skipped or replaced, and why

| Item | Decision | Date |
|---|---|---|
| Many small simulated customers, and a scheduler | Replaced by three departures in a row | 24 December |
| 5M, 10M or all rows | Skipped: more rows do not make retraining expensive here | 25 December |
| New datasets, large code restructure | Skipped: too risky this close to the deadline | 25 December |
| All 24 departure orders | Skipped: four balanced orders are enough | 25 December |
| More training seeds | Replaced by new data splits: seeds never change the split | 30 December |
| Departures in a row with large models | Open: decide after the large-model run | 30 December |

## Paper text still to write

- Motivation section from the checked sources (on hold).
- Figures and tables from the 2M run.
- Define "no-op" at first use, and use one citation style throughout.
- Write "membership-test gap to retraining", not "privacy gap".
- Show results per network. In CIC, 86% of the test attacks are of one type that its own training part does not contain.

## See or undo any code edit

The history is local. Nothing is uploaded.

```bash
git log --oneline
```

Each line is one edit. `git show ID` shows exactly what it changed, and `git revert ID` undoes it. Undo the newest edit first: edit 3 builds on edit 2.

## Files to and from the DGX

**New code to the DGX**, only when nothing is running there. Claude makes `code_for_dgx.tgz`. Put it in your home folder on the DGX, then unpack it there:

```bash
tar -xzf ~/code_for_dgx.tgz -C ~/src/netflow-unlearn
```

It holds only code and these notes, so results and datasets cannot be overwritten. Do not drag the whole project folder over the old one: "Replace" would delete the datasets and results on the DGX.

**Results back:** give Claude `results_for_mac.tgz` from the project folder on the DGX. The models stay there, so do not delete anything on the DGX.
