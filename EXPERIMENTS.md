# Experiment checklist

**Rule: an experiment is done only when its result file exists.**
"Built" means the code is there and tested. "Run" means it finished on the real datasets. These are two different things.

Check the "Run" column against your files at any time, here or on the DGX, from the project folder:

```bash
grep -E '^[a-z0-9-]+  +artifacts/' EXPERIMENTS.md | while read -r name file; do if [ -e "$file" ] || [ -e "artifacts 2/${file#artifacts/}" ]; then echo "run      $name"; else echo "NOT RUN  $name"; fi; done
```

On this Mac the new results are in `artifacts 2`. That folder also holds every older result.

## Status on 2 January 2027: everything has run except SISA

| Experiment | Question it answers | Built | Run |
|---|---|---|---|
| Main comparison, small models, at 250K, 1M and 2M rows | Do the methods match retraining? | yes | **yes** |
| Fine-tuning, plain and with SCRUB-R's time budget | Does any method beat the simplest one? | yes | **yes**, 2M |
| False alarms | How many attacks are caught at 1% and 0.1% false alarms? | yes | **yes**, 2M |
| Retraining against retraining | How far apart are two retrained models? | yes | **yes**, 2M |
| Weight tests | Why does shrinking weights hurt? | yes | **yes**, 2M |
| Whole network against random flows | Is losing a whole network different? | yes | **yes**, 2M |
| Three departures in a row | Do errors and costs build up? | yes | **yes**, 2M |
| A. Short retraining (1, 2 and 5 epochs) | Is a much shorter retraining good enough? | yes | **yes**, 2M |
| B. Conversation control | Does random deletion only look easy because near-copies stay behind? | yes | **yes**, 2M |
| C. Five new data splits | Do the findings hold on other splits? | yes | **yes**, 2M |
| Large models | Do the methods fail only because the models are tiny? | yes | **yes**, 250K |
| D. Sums detector | Can a detector be built so that a network can leave exactly? | yes | **yes**, 2M, five splits, large |
| E. One model per network | Why share data at all? | yes | **yes**, 2M and five splits. Large: **no** |
| F. SISA: the networks' own models vote together | Can separate models keep what sharing gives, and still let a network leave exactly? | yes | **no** |

All rows above C used the small models (16,994 and 8,770 weights) and one data split. C used the small models on five other splits. The large models have 775,682 and 1,235,970 weights.

## What came out

Read by the rules fixed on 30 December. F1 is for the networks that stay. Two numbers such as .82 / .89 are MLP / Transformer. "Trace left" is the membership-test gap to retraining as a share of the untouched model's gap: 100% means nothing was forgotten, 0% means like retraining.

| Experiment | Answer | Numbers |
|---|---|---|
| A. Short retraining | **Not good enough** | F1 .62 to .65 / .60 to .77 with 1 to 5 epochs, against .82 / .89 with 20. The loss is on three of four networks, not only CIC. |
| B. Conversation control | **The finding stands**, for three of four networks | Membership-test gap of the untouched model: .015 / .038 after deleting whole conversations, .273 / .306 after a network leaves. Two retrainings differ by .057 / .053. UNSW shows no gap either way. DC-SSD changes F1 by .00 / .00 after conversations, by -.14 / -.38 after a network. The published SSD at threshold 2 loses .00 / .02 against doing nothing after conversations, .16 / .16 after a network. On the deleted flows SCRUB-R is further from retraining than doing nothing in all 72 random, matched and conversation deletions, and closer in all 24 network departures (found by GPT, checked). |
| C. Five new splits | **Most findings hold** | On all five: SSD at its default changes nothing. SSD at threshold 2 and DC-SSD lose .12 to .50 F1. Fine-tuning is at most .011 below retraining on any split, but leaves 99% / 96% of the trace. Not on all: SCRUB-R loses more than .02 F1 on 4 / 2 of 5 splits; it leaves 46% / 42% of the trace. |
| Large models | **They fail in the same ways.** SCRUB-R does better | F1 before deletion .84 / .94, so they work. SSD at threshold 2 and DC-SSD lose .17 to .36 F1. Fine-tuning leaves 93% / 89% of the trace. SCRUB-R takes 85% / 32% of the retraining time (small models on the same data: 86% / 83%) and loses .03 / .02 F1, in the worst run .25 / .16. |
| D. Sums detector | **Half pass** | Leaving is exact in 44 of 44 departures and takes under 0.1 s, against 427 / 666 s for retraining. First split: F1 +.034 / -.037 and attacks caught at 1% +.080 / +.003 against retraining. New splits: 2 pass, 2 half, 1 fail; on average F1 +.071 / -.002, caught +.040 / -.033. Large run: pass. |
| E. One model per network | **Sharing helps**, on all six splits with the Transformer | CIC's test part always has an attack type that its own training part lacks: SSH guessing, DoS Hulk or DoS GoldenEye, 48% to 87% of its test attacks. At 1% false alarms the shared Transformer catches 99% to 100% of them, CIC's own 16% on average (0% to 64%). The shared MLP helps on 4 of 6 splits. |

**Weak points the paper must say:**

- Sums detector on BoT: BoT has only about 265 normal flows, too few for a strict cutoff, so the rule leaves it out. There the sums detector catches at most 3% of the attacks, the retrained networks 30% to 96%.
- Sums detector, one table per network: about as good as the shared one (new splits: F1 .025 lower, caught at 1% .085 higher, both within the margin of error). With this detector sharing shows no clear gain. The case for sharing rests on the Transformer.
- Sums detector with 4,096 units: better on average (new splits, against the Transformer: F1 +.014, caught -.008). The main size was fixed at 2,048 before the results, so this is a second result, not the main one.
- E's 99% to 100% is with all four networks. After a departure the retrained Transformer catches 90% of these attacks on average: 98% when BoT leaves, 94% when ToN leaves and 76% when UNSW leaves (0% on split 4). So a network that leaves can take away what protects another.
- SCRUB-R "costs about as much as retraining" only for the small models and the large MLP.
- SCRUB-R's 24 of 24 is for the deleted training flows on the first split. On the departed network's test flows it is 20 of 24 there, 30 of 40 on the new splits and 15 of 24 with the large models. For the remaining networks it moves away from retraining in most cases (17 of 24, 25 of 40, 17 of 24).
- A, B and the large models used one data split.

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
e-separate-large       artifacts/netflow_unlearning/large_250K/separate_models/completed.json
f-sisa                 artifacts/netflow_unlearning/V2_2M/sisa/completed.json
f-sisa-split-1         artifacts/netflow_unlearning/split_1/sisa/completed.json
f-sisa-split-2         artifacts/netflow_unlearning/split_2/sisa/completed.json
f-sisa-split-3         artifacts/netflow_unlearning/split_3/sisa/completed.json
f-sisa-split-4         artifacts/netflow_unlearning/split_4/sisa/completed.json
f-sisa-split-5         artifacts/netflow_unlearning/split_5/sisa/completed.json
f-sisa-large           artifacts/netflow_unlearning/large_250K/sisa/completed.json
```

## Run everything that has not run

One command, on the DGX, in the project folder, inside `tmux`. About 2 hours and 15 minutes (an estimate): SISA on the 2M run and the five splits takes about 40 minutes, the large models about 1.5 hours.

```bash
bash run_missing.sh
```

- First it lists what is still to run. Now that should be exactly these eight: `e-separate-large`, `f-sisa`, `f-sisa-split-1` to `f-sisa-split-5` and `f-sisa-large`.
- It skips the eleven finished steps in a few minutes. They only say "already complete, skipped".
- If it stops, start it again. It skips what is finished and repeats only what is not.
- It says "ALL DONE" only if every result file exists.
- After every step it packs all tables into `results_for_mac.tgz` (no models, so it stays small).

The same command ran A to E, the large models and the new splits from 30 December to 1 January 2027, in 48 hours.

**What happens to old results:** nothing is deleted.

| Part | Old results |
|---|---|
| F, and E with the large models | Not touched. One new folder `sisa` inside each of the seven runs, and one new folder `separate_models` inside `large_250K`. |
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

### F. SISA, about 40 minutes, and about 1.5 hours for the large models

```bash
for r in V2_2M split_1 split_2 split_3 split_4 split_5; do netflow-unlearn extras artifacts/netflow_unlearning/$r sisa; done
```

```bash
netflow-unlearn extras artifacts/netflow_unlearning/large_250K separate-models sisa
```

- **What it is:** the best-known way to make leaving exact (Bourtoule et al., IEEE S&P 2021). The data is split into groups, each group gets its own model, and the models vote. Here each network is a group, so a network leaves by deleting its model.
- **Runs:** the own models of E vote on the flows of every network, for all four departures and every possible group of networks. There are three ways to vote: the average of the probabilities (`sisa`, the main one), the majority (`sisa-majority`, the paper's default) and one alarm is enough, within each network's own false-alarm budget (`sisa-any-alarm`, our addition). The 64 small models are already saved. For the large run, 24 models are trained first, which also gives E at that size.
- **Leaves out:** SISA's slices, which only save time when a model is retrained, and here none is. Groups that mix networks, because then every model must be retrained when a network leaves. Membership tests, because the models that stay never saw the network.
- **Reading it** (fixed on 2 January, before any result):
  1. *What does exact leaving cost?* `sisa` against `retrained` of the same model type, with the limits of D: F1 and attacks caught at 1% false alarms both at most 0.02 lower. *Pass* for both model types, *half pass* for one, *fail* for none. Count it for the first split, the five new ones and the large run.
  2. *Does voting keep what sharing gives?* CIC's attacks of types that are missing from its own training part, Transformer, 1% false alarms, averaged over departures and the six splits. The retrained shared model catches 90% of them, CIC's own model 15%. *Keeps it* if SISA makes up at least 80% of that distance (75% caught), *loses it* below 20% (30% caught), *keeps a part* in between.
  3. *Ours or SISA?* Averages over the six splits. The sums detector is better only if it leads by more than 0.02, in F1 and in attacks caught at 1%, against both model types and every way to vote. SISA is better if one of its versions leads the sums detector by more than 0.02 in both. Otherwise neither is.
  4. All three votes are reported, whatever comes out. `sisa` stays the main one.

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
| Sums detector: count normal and attack flows equally, to help BoT | Tried on older real flows (three splits, ToN cut to BoT's number of normal flows), not used: no reliable gain there, and UNSW falls from .80 to .44 caught at 1% | 2 January |
| Departures in a row with large models | Open. Suggested: skip, one departure already shows time and damage at that size | 2 January |

## Paper text still to write

- Motivation section from the checked sources (on hold).
- Figures and tables from the 2M run, the five splits and the large run.
- Define "no-op" at first use, and use one citation style throughout.
- Write "membership-test gap to retraining", not "privacy gap".
- Show results per network. On every split, CIC's test part has an attack type that its own training part does not contain.
- The weak points under "What came out".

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
