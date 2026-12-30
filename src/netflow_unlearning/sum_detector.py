"""Optional stage: a detector that a network can leave exactly.

Its training is a sum over networks, so forgetting a network means leaving its
part out of the sum:

1. Every flow is described by its inputs and by simple random units that were
   drawn before any data was seen.
2. Each network adds up its own table: the products of every pair of these
   features, and the features signed by label.
3. The detector is the solution of one linear system (ridge regression) in the
   total of the tables of the networks that take part.

Tables hold whole numbers, so adding and subtracting them involves no rounding.
Subtracting a table leaves, bit for bit, what the other networks alone give,
whatever the order. The stage checks this by building each remaining table again
from the raw flows. The retrained model and the detector are thus the same
thing, and there is no gap left that a membership test could measure.

Two limits. A table is not anonymous. And whoever holds the total from before
*and* after a departure can compute the table of the network that left.

Exact forgetting of sums is known (Cao and Yang, IEEE S&P 2015). The question
here is what it costs in detection, next to neural networks retrained without
the same network, on the same flows and with the same rules.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .false_alarms import (
    MIN_EXPECTED_ALARMS,
    TARGET_RATES,
    _measure,
    _measure_all,
)
from .stage import ORIGINAL, RETRAINED, FinishedRun, Rows, aggregate_across_seeds, run_stage

STAGE = "sum_detector"
# The recipe was fixed on older data (NF-v1) before this stage saw any NF-v3 flow.
UNITS = 2048
SIZES = (1024, 2048, 4096)  # reported too, to show what the number of units changes
INPUTS_PER_UNIT = 4  # at most
SMOOTHING = 1e-6  # ridge penalty, as a share of the average diagonal entry
STEP = 4096  # features are whole multiples of 1 / STEP

DETECTOR = "sum-detector"  # listed beside the neural architectures
BEFORE = "all-networks"
AFTER = "after-departure"
OWN = "own-table-only"
EITHER = "own-or-shared"
MEASURED = ("f1_attack", "recall", "false_alarm_rate")


class RandomFeatures:
    """The inputs and random units, as whole numbers.

    A unit looks at one to four inputs and is zero on one side of a random line,
    like a neuron that is never trained. Weights and offsets are whole numbers
    too, so a flow gets the same features in any batch and on any machine. The
    first units of a seed are the same whatever their number.
    """

    def __init__(self, inputs: int, seed: int, units: int) -> None:
        rng = np.random.default_rng([seed, inputs])
        self.weights = np.zeros((inputs, units))
        self.offsets = np.zeros(units)
        for unit in range(units):
            count = rng.integers(1, min(INPUTS_PER_UNIT, inputs) + 1)
            chosen = rng.choice(inputs, count, replace=False)
            direction = rng.normal(size=count)
            direction = np.rint(1024 * direction / np.linalg.norm(direction))
            bend = np.rint(STEP * rng.uniform(0, 0.9, size=count))
            self.weights[chosen, unit] = direction
            self.offsets[unit] = -(direction * bend).sum()
        self.size = 1 + inputs + units

    def __call__(self, x: np.ndarray) -> np.ndarray:
        inputs = np.rint(np.asarray(x, dtype=np.float64) * STEP)
        output = np.empty((len(inputs), self.size))
        output[:, 0] = STEP  # stands for 1
        output[:, 1:1 + inputs.shape[1]] = inputs
        units = output[:, 1 + inputs.shape[1]:]
        np.matmul(inputs, self.weights, out=units)
        units += self.offsets
        np.maximum(units, 0, out=units)
        # 1024 * STEP stands for 1 up to here; units count four times as much as inputs.
        units /= 1024 / 4
        return np.rint(output, out=output)


@dataclass
class Table:
    """All that is kept of a network's training flows."""

    products: np.ndarray
    signed: np.ndarray
    flows: int

    def __add__(self, other: Table) -> Table:
        return Table(
            self.products + other.products, self.signed + other.signed,
            self.flows + other.flows,
        ).checked()

    def __sub__(self, other: Table) -> Table:
        return Table(
            self.products - other.products, self.signed - other.signed,
            self.flows - other.flows,
        )

    def corner(self, size: int) -> Table:
        """The table that the first ``size`` features alone would give."""

        return Table(self.products[:size, :size], self.signed[:size], self.flows)

    def checked(self) -> Table:
        """Refuse sizes at which 64-bit numbers could start to round.

        The diagonal holds sums of squares. It only grows, and it bounds every
        other entry on the way, so its final value is enough to check.
        """

        if self.products.diagonal().max() >= 2**53:
            raise OverflowError("Too many flows for exact tables; use a smaller STEP")
        return self

    def checksum(self) -> str:
        numbers = np.append(self.products.ravel(), self.signed).astype(np.int64)
        return hashlib.sha256(numbers.tobytes()).hexdigest()


def build_table(
    features: RandomFeatures, x: np.ndarray, y: np.ndarray, batch_size: int = 4_096
) -> Table:
    products = np.zeros((features.size, features.size))
    signed = np.zeros(features.size)
    for start in range(0, len(x), batch_size):
        batch = features(x[start:start + batch_size])
        products += batch.T @ batch
        signed += np.where(y[start:start + batch_size] == 1, 1.0, -1.0) @ batch
    return Table(products, signed, len(x)).checked()


def add_up(tables: Mapping[str, Table]) -> Table:
    first, *others = tables.values()
    for table in others:
        first = first + table
    return first


def solve_detector(table: Table) -> np.ndarray:
    """Ridge regression on labels +1 (attack) and -1 (benign); every flow counts once."""

    from scipy.linalg import solve

    matrix = table.products / STEP**2  # powers of two, so nothing is rounded
    matrix[np.diag_indices_from(matrix)] += SMOOTHING * matrix.diagonal().mean()
    return solve(matrix, table.signed / STEP, assume_a="pos")


def detector_scores(
    features: RandomFeatures, weights: np.ndarray, x: np.ndarray, batch_size: int = 4_096
) -> np.ndarray:
    """One score per flow and detector (column of ``weights``); attack if at least 0."""

    return np.concatenate([
        features(x[start:start + batch_size]) @ (weights / STEP)
        for start in range(0, len(x), batch_size)
    ])


def own_or_shared(
    own: Mapping[str, np.ndarray], shared: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Alarm if either detector finds a flow unusual, within one false-alarm budget.

    A score becomes the number of the network's benign validation flows that
    score at least as high. The detector with the smaller number decides.
    """

    def higher_benign_flows(scores: Mapping[str, np.ndarray], part: str) -> np.ndarray:
        benign = np.sort(scores["validation"])
        return len(benign) - np.searchsorted(benign, scores[part], side="left")

    return {
        part: -np.minimum(
            higher_benign_flows(own, part), higher_benign_flows(shared, part)
        ).astype(np.float64)
        for part in own
    }


def _f1(row: Mapping[str, object]) -> float:
    caught = row["recall"] * row["test_attack_flows"]
    false_alarms = row["false_alarm_rate"] * row["test_benign_flows"]
    return 2 * caught / (caught + false_alarms + row["test_attack_flows"])


def _departures(run: FinishedRun, tables: Mapping[str, Table], seed: int) -> Rows:
    """Let every network leave once, and build what remains again from its flows."""

    features = RandomFeatures(run.prepared.input_dim, seed, UNITS)
    tables = {name: table.corner(features.size) for name, table in tables.items()}
    total = add_up(tables)
    solve_detector(total)  # the detector in use before the departure
    rows: Rows = []
    for leaving in tables:
        started = time.perf_counter()
        remaining = total - tables[leaving]
        solve_detector(remaining)
        departure_seconds = time.perf_counter() - started

        staying = [split for name, split in run.domains.items() if name != leaving]
        x = np.concatenate([split.x_train for split in staying])
        y = np.concatenate([split.y_train for split in staying])
        order = np.random.default_rng(seed).permutation(len(x))
        x, y = x[order], y[order]
        started = time.perf_counter()
        rebuilt = build_table(features, x, y)
        solve_detector(rebuilt)
        rebuild_seconds = time.perf_counter() - started

        checksums = remaining.checksum(), rebuilt.checksum()
        if checksums[0] != checksums[1]:
            raise RuntimeError(f"{leaving} did not leave exactly; this is a bug")
        rows.append({
            "seed": seed,
            "forgotten_domain": leaving,
            "leaving_flows": tables[leaving].flows,
            "remaining_flows": remaining.flows,
            "departure_seconds": departure_seconds,
            "rebuild_from_flows_seconds": rebuild_seconds,
            "checksum_after_departure": checksums[0],
            "checksum_rebuilt_without_it": checksums[1],
        })
    return rows


def _one_draw(run: FinishedRun, seed: int) -> dict[str, Rows]:
    """All detectors of one draw of random units, next to the networks of this seed."""

    domains = run.domains
    names = tuple(domains)
    features = RandomFeatures(run.prepared.input_dim, seed, max(SIZES))
    tables = {
        name: build_table(features, split.x_train, split.y_train)
        for name, split in domains.items()
    }
    departures = _departures(run, tables, seed)

    # The main detector for every group of networks that can be present, and the
    # other sizes for every single departure.
    groups = [
        group for size in range(1, len(names) + 1) for group in combinations(names, size)
    ]
    detectors = [(group, UNITS) for group in groups] + [
        (group, units)
        for units in SIZES if units != UNITS
        for group in combinations(names, len(names) - 1)
    ]

    def solved(group: tuple[str, ...], units: int) -> np.ndarray:
        table = add_up({name: tables[name] for name in group})
        weights = solve_detector(table.corner(1 + run.prepared.input_dim + units))
        return np.pad(weights, (0, features.size - len(weights)))  # unused units

    weights = np.column_stack([solved(*detector) for detector in detectors])
    scores = {
        name: {
            "test": detector_scores(features, weights, split.x_test),
            "validation": detector_scores(features, weights, split.x_val[split.y_val == 0]),
        }
        for name, split in domains.items()
    }

    def scored_by(
        group: tuple[str, ...], name: str, units: int = UNITS
    ) -> dict[str, np.ndarray]:
        column = detectors.index((group, units))
        return {part: values[:, column] for part, values in scores[name].items()}

    networks: Rows = []
    types: Rows = []
    for forgotten in names:
        staying = tuple(name for name in names if name != forgotten)
        before = {name: scored_by(names, name) for name in names}
        after = {name: scored_by(staying, name) for name in names}
        own = {name: scored_by((name,), name) for name in names}
        either = {name: own_or_shared(own[name], after[name]) for name in names}
        other_sizes = {
            f"{AFTER}-{units}-units": {name: scored_by(staying, name, units) for name in names}
            for units in SIZES if units != UNITS
        }
        results = {BEFORE: before, AFTER: after, OWN: own, EITHER: either, **other_sizes}
        for model, result in results.items():
            for output, rows in zip((networks, types), _measure(
                run,
                {
                    "architecture": DETECTOR, "seed": seed,
                    "forgotten_domain": forgotten, "model": model,
                },
                {name: result[name]["test"] for name in names},
                {name: result[name]["validation"] for name in names},
            ), strict=True):
                if model in (OWN, EITHER):
                    rows = only_own(rows)
                if model == EITHER:  # counts have no usual cutoff
                    rows = [row for row in rows if row["operating_point"] != "p>=0.5"]
                output += rows
    for architecture in run.config.models.architectures:
        measured = _measure_all(run, architecture, seed, (ORIGINAL, RETRAINED))
        networks += measured["by_network"]
        types += measured["by_attack_type"]

    # Every group again on its own networks, for departures of more than one.
    by_group: Rows = []
    for group in groups:
        rows, _ = _measure(
            run,
            {
                "seed": seed, "present": " + ".join(group), "networks_present": len(group),
                "forgotten_domain": None,
            },
            {name: scored_by(group, name)["test"] for name in names},
            {name: scored_by(group, name)["validation"] for name in names},
        )
        by_group += [row for row in only_own(rows) if row["evaluation_domain"] in group]
    for row in networks + by_group:
        row["cutoff"] = row.pop("cutoff_log_odds")
        row["f1_attack"] = _f1(row)
    return {
        "by_network": networks, "by_attack_type": types,
        "by_group": by_group, "departures": departures,
    }


def only_own(rows: Rows) -> Rows:
    """A network's own detector leaves with it and cannot share a cutoff with others."""

    return [
        row for row in rows
        if row["evaluation_scope"] == "retained"
        and not row["operating_point"].startswith("shared")
    ]


def _reliable(rows: pd.DataFrame) -> pd.DataFrame:
    """Only networks that take part, without cells that rest on too few flows."""

    rows = rows[rows["evaluation_scope"] == "retained"].copy()
    for column, enough in {
        "f1_attack": "enough_flows_for_cutoff",
        "recall": "enough_flows_for_cutoff",
        "false_alarm_rate": "enough_flows_for_false_alarms",
    }.items():
        rows[column] = rows[column].where(rows[enough])
    return rows


def compare_detectors(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """One row per detector and departure: averages over the networks that stay.

    ``unseen_attack_*`` covers only attack types that are missing from a network's
    own training flows, so that only other networks could have taught them.
    ``*_vs_mlp`` and ``*_vs_transformer`` are differences from that neural network
    retrained without the same network.
    """

    keys = ["architecture", "model", "seed", "forgotten_domain"]
    staying = _reliable(tables["by_network"])
    index = pd.MultiIndex.from_frame(staying[keys].drop_duplicates())

    def mean(rows: pd.DataFrame, column: str, point: str) -> pd.Series:
        rows = rows[rows["operating_point"] == point]
        return rows.groupby(keys)[column].mean().reindex(index)

    rates = [f"{rate * 100:g}%" for rate in TARGET_RATES]
    columns = {"f1": mean(staying, "f1_attack", "p>=0.5")}
    for rate in rates:
        columns[f"recall_at_{rate}"] = mean(staying, "recall", f"own@{rate}")
    if "by_attack_type" in tables:
        types = tables["by_attack_type"]
        unseen = types[
            types["counted"] & (types["train_flows"] == 0)
            & (types["evaluation_scope"] == "retained")
        ]
        for rate in rates:
            columns[f"unseen_attack_recall_at_{rate}"] = mean(unseen, "recall", f"own@{rate}")
    summary = pd.DataFrame(columns)
    same_departure = index.droplevel(["architecture", "model"])
    for column in columns:
        for architecture in index.unique("architecture").drop(DETECTOR, errors="ignore"):
            retrained = summary[column].xs(
                (architecture, RETRAINED), level=("architecture", "model")
            )
            summary[f"{column}_vs_{architecture.split('_')[-1]}"] = (
                summary[column] - retrained.reindex(same_departure).to_numpy()
            )
    for rate in rates:
        summary[f"false_alarm_rate_at_{rate}"] = mean(
            staying, "false_alarm_rate", f"own@{rate}"
        )
    summary = summary.reset_index()
    return {
        "summary": summary,
        "summary_aggregated": aggregate_across_seeds(
            summary, ["architecture", "model", "forgotten_domain"], overall="forgotten_domain"
        ),
        "by_network_aggregated": aggregate_across_seeds(
            staying[[
                "architecture", "model", "seed", "operating_point", "evaluation_domain",
                *MEASURED,
            ]],
            ["architecture", "model", "operating_point", "evaluation_domain"],
        ),
    }


def _summarize(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {
        **compare_detectors(tables),
        "by_group_aggregated": aggregate_across_seeds(
            _reliable(tables["by_group"])[[
                "present", "networks_present", "seed", "operating_point",
                "evaluation_domain", *MEASURED,
            ]],
            ["present", "networks_present", "operating_point", "evaluation_domain"],
        ),
        "departures_aggregated": aggregate_across_seeds(
            tables["departures"], ["forgotten_domain"], overall="forgotten_domain"
        ),
    }


def run_sum_detector(run_dir: str | Path | FinishedRun, *, device: str | None = None) -> Path:
    """Build the detector for a finished run and let every network leave it."""

    run = FinishedRun.open(run_dir, device)
    if run.config.data.scaler != "fixed_log":
        raise ValueError("Exact departures need inputs scaled without data (scaler fixed_log)")

    def work(seed: int):
        return lambda folder: _one_draw(run, seed)

    return run_stage(
        run,
        STAGE,
        {
            "random_units": UNITS,
            "other_sizes": SIZES,
            "inputs_per_unit": INPUTS_PER_UNIT,
            "smoothing": SMOOTHING,
            "step": STEP,
            "target_rates": TARGET_RATES,
            "min_expected_alarms": MIN_EXPECTED_ALARMS,
        },
        {f"seed_{seed}": work(seed) for seed in run.config.training.seeds},
        _summarize,
    )
