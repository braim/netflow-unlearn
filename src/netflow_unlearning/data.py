"""NetFlow loading, common-schema construction, and leakage-safe splitting."""

from __future__ import annotations

import glob
import hashlib
import json
import math
import re
import warnings
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataConfig, DatasetConfig


SUPPORTED_SUFFIXES = {".csv", ".parquet", ".pq"}
LABEL_ALIASES = ("LABEL", "BINARY_LABEL", "TARGET", "CLASS")
ATTACK_NAME_COLUMNS = ("ATTACK", "ATTACK_CAT", "ATTACK_CATEGORY")
UNNAMED_ATTACK = "unspecified"
BENIGN_TOKENS = {
    "0",
    "benign",
    "normal",
    "normal.",
    "background",
    "legitimate",
    "false",
    "no",
    "nonattack",
    "non_attack",
    "non-attack",
}

# Identifiers make domain recognition easy without describing flow behaviour.
# This is the same exclusion policy used by the existing notebooks, expanded
# with common spelling variants.
EXCLUDED_COLUMNS = {
    "ATTACK",
    "ATTACK_CAT",
    "ATTACK_CATEGORY",
    "DATASET",
    "DATE",
    "TIMESTAMP",
    "FLOW_ID",
    "ROW_ID",
    "ID",
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "IPV6_SRC_ADDR",
    "IPV6_DST_ADDR",
    "SRC_IP",
    "DST_IP",
    "SOURCE_IP",
    "DESTINATION_IP",
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "SRC_PORT",
    "DST_PORT",
    "SOURCE_PORT",
    "DESTINATION_PORT",
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
    "FLOW_DURATION_MILLISECONDS",
    "NF_SOURCE_FILE",
    "NF_SOURCE_ROW",
}


def canonical_name(value: object) -> str:
    """Return a stable, case-insensitive feature name."""

    name = re.sub(r"[^A-Z0-9]+", "_", str(value).strip().upper()).strip("_")
    if not name:
        raise ValueError(f"Empty column name after canonicalization: {value!r}")
    return name


def _domain_seed(base_seed: int, domain_name: str, purpose: str) -> int:
    """Derive a seed unaffected by dataset ordering or leave-one-out removal."""

    payload = f"{base_seed}\x1f{domain_name}\x1f{purpose}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def _canonicalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    names = [canonical_name(column) for column in frame.columns]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Columns collide after canonicalization: {duplicates}")
    result = frame.copy()
    result.columns = names
    return result


def _files_below(root: Path, pattern: str) -> list[Path]:
    return sorted(
        {
            path.resolve()
            for path in root.glob(pattern)
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        }
    )


def resolve_dataset_files(
    spec: DatasetConfig, allow_kaggle_download: bool = True
) -> list[Path]:
    """Resolve local data first and optionally fall back to Kaggle.

    No download is attempted when at least one matching local file exists.
    """

    files: list[Path] = []
    if spec.path:
        expanded = str(Path(spec.path).expanduser())
        if any(character in expanded for character in "*?["):
            files = sorted(
                Path(match).resolve()
                for match in glob.glob(expanded, recursive=True)
                if Path(match).is_file()
                and Path(match).suffix.lower() in SUPPORTED_SUFFIXES
            )
        else:
            candidate = Path(expanded)
            if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SUFFIXES:
                files = [candidate.resolve()]
            elif candidate.is_dir():
                files = _files_below(candidate, spec.file_pattern)

    if not files and spec.kaggle_slug and allow_kaggle_download:
        try:
            import kagglehub  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                f"No local files found for {spec.name!r}. Install kagglehub or "
                "put the dataset at the configured local path."
            ) from exc
        downloaded = Path(kagglehub.dataset_download(spec.kaggle_slug))
        files = _files_below(downloaded, spec.file_pattern)

    if not files:
        local_hint = f" at {spec.path!r}" if spec.path else ""
        download_hint = (
            f" (Kaggle fallback {spec.kaggle_slug!r})" if spec.kaggle_slug else ""
        )
        raise FileNotFoundError(
            f"No CSV/Parquet files found for {spec.name!r}{local_hint}{download_hint}."
        )
    if len(files) > 1 and not spec.allow_multiple_files:
        preview = [str(path) for path in files[:8]]
        raise ValueError(
            f"{spec.name!r} matched {len(files)} files, which could silently "
            "concatenate mirrors or duplicate exports. Narrow file_pattern, or "
            "set allow_multiple_files=True only when these are intentional shards. "
            f"Matches: {preview}"
        )
    return files


def _iter_file_chunks(
    path: Path, csv_chunk_rows: int, encoding: str = "utf-8"
) -> Iterator[pd.DataFrame]:
    if path.suffix.lower() == ".csv":
        # Encoding is explicit.  Retrying a partially-consumed generator with a
        # second encoding can duplicate every chunk yielded before a late decode
        # error, so a silent fallback is deliberately forbidden.
        yield from pd.read_csv(
            path,
            chunksize=csv_chunk_rows,
            low_memory=False,
            on_bad_lines="error",
            encoding=encoding,
        )
        return

    # Prefer row-group iteration so a large Parquet file is not materialized at
    # once.  pandas remains a fallback for environments without pyarrow.
    try:
        import pyarrow.parquet as pq  # type: ignore

        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=csv_chunk_rows):
            yield batch.to_pandas()
    except ImportError:
        yield pd.read_parquet(path)


def _uniform_sample_files(
    files: Sequence[Path],
    limit: int | None,
    csv_chunk_rows: int,
    seed: int,
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """Read files with an exact bounded uniform sample.

    Every row receives an i.i.d. random priority and the smallest ``limit``
    priorities are retained.  Unlike taking the first N rows, this does not
    bias a time-ordered NetFlow file, and memory is O(limit + chunk size).
    """

    rng = np.random.default_rng(seed)
    priority_column = "__NF_UNLEARNING_SAMPLE_PRIORITY__"
    reservoir: pd.DataFrame | None = None
    observed = 0

    if limit is None:
        warnings.warn(
            "sample_rows=None materializes the complete corpus in memory; use a "
            "bounded, predeclared sample for ordinary experiments.",
            ResourceWarning,
            stacklevel=2,
        )

    for path in files:
        file_row_offset = 0
        for chunk in _iter_file_chunks(path, csv_chunk_rows, encoding=encoding):
            if chunk.empty:
                continue
            if priority_column in chunk.columns:
                raise ValueError(f"Reserved column exists in {path}: {priority_column}")
            reserved = {"NF_SOURCE_FILE", "NF_SOURCE_ROW"} & {
                canonical_name(column) for column in chunk.columns
            }
            if reserved:
                raise ValueError(
                    f"Reserved provenance columns exist in {path}: {reserved}"
                )
            chunk = chunk.copy()
            chunk["NF_SOURCE_FILE"] = str(path)
            chunk["NF_SOURCE_ROW"] = np.arange(
                file_row_offset, file_row_offset + len(chunk), dtype=np.int64
            )
            file_row_offset += len(chunk)
            observed += len(chunk)
            if limit is None:
                reservoir = (
                    chunk
                    if reservoir is None
                    else pd.concat([reservoir, chunk], ignore_index=True, sort=False)
                )
                continue

            priorities = rng.random(len(chunk))
            if len(chunk) > limit:
                keep = np.argpartition(priorities, limit - 1)[:limit]
                chunk = chunk.iloc[keep].copy()
                priorities = priorities[keep]
            chunk[priority_column] = priorities
            reservoir = (
                chunk
                if reservoir is None
                else pd.concat([reservoir, chunk], ignore_index=True, sort=False)
            )
            if len(reservoir) > 2 * limit:
                reservoir = reservoir.nsmallest(limit, priority_column).copy()

    if reservoir is None or reservoir.empty:
        raise ValueError(
            f"Dataset files contain no rows: {[str(path) for path in files]}"
        )
    if limit is not None:
        reservoir = reservoir.nsmallest(min(limit, len(reservoir)), priority_column)
        reservoir = reservoir.drop(columns=[priority_column])
    reservoir = reservoir.reset_index(drop=True)
    reservoir.attrs["rows_observed"] = observed
    return reservoir


def _find_label_column(frame: pd.DataFrame, requested: str | None) -> str:
    if requested:
        candidate = canonical_name(requested)
        if candidate not in frame.columns:
            raise ValueError(
                f"Configured label column {requested!r} is absent. "
                f"Columns include: {list(frame.columns)[:20]}"
            )
        return candidate
    for candidate in LABEL_ALIASES:
        if candidate in frame.columns:
            return candidate
    if "ATTACK" in frame.columns:
        return "ATTACK"
    raise ValueError(
        "No binary label found. Set label_column in the dataset configuration."
    )


def _binary_labels(
    series: pd.Series,
    dataset_name: str,
    require_zero_one_numeric: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize common binary/named labels and return labels plus valid mask."""

    valid = ~series.isna()
    if not valid.any():
        raise ValueError(f"{dataset_name}: every label is missing")
    clean = series[valid]

    numeric = pd.to_numeric(clean, errors="coerce")
    if numeric.notna().all():
        values = np.sort(numeric.unique())
        if set(values.tolist()).issubset({0, 1}):
            encoded = numeric.astype(np.int64).to_numpy()
        elif require_zero_one_numeric:
            raise ValueError(
                f"{dataset_name}: strict protocol requires numeric labels encoded "
                f"as 0=benign and 1=attack; found {values[:10].tolist()}"
            )
        elif len(values) == 2:
            encoded = (numeric.to_numpy() == values[-1]).astype(np.int64)
        elif 0 in values:
            # Some corpora encode attack families as positive integers.
            encoded = (numeric.to_numpy() != 0).astype(np.int64)
        else:
            raise ValueError(
                f"{dataset_name}: numeric label has no benign zero and is not "
                f"binary (values start {values[:10].tolist()})"
            )
    else:
        if require_zero_one_numeric:
            examples = sorted(clean.astype(str).unique().tolist())[:10]
            raise ValueError(
                f"{dataset_name}: strict protocol requires numeric labels encoded "
                f"as 0=benign and 1=attack; found text labels {examples}"
            )
        normalized = clean.astype(str).str.strip().str.lower()
        benign_mask = normalized.isin(BENIGN_TOKENS)
        if not benign_mask.any():
            examples = sorted(normalized.unique().tolist())[:10]
            raise ValueError(
                f"{dataset_name}: cannot identify a benign label among {examples}"
            )
        encoded = (~benign_mask).astype(np.int64).to_numpy()

    labels = np.full(len(series), -1, dtype=np.int64)
    labels[np.flatnonzero(valid.to_numpy())] = encoded
    valid_mask = labels >= 0
    classes, counts = np.unique(labels[valid_mask], return_counts=True)
    if classes.tolist() != [0, 1]:
        raise ValueError(
            f"{dataset_name}: both benign (0) and attack (1) are required; "
            f"found {dict(zip(classes.tolist(), counts.tolist(), strict=True))}"
        )
    if counts.min() < 3:
        raise ValueError(
            f"{dataset_name}: each class needs at least 3 rows for train/val/test"
        )
    return labels[valid_mask], valid_mask


def _attack_names(
    frame: pd.DataFrame, labels: np.ndarray
) -> tuple[list[str], np.ndarray] | None:
    """Attack names and one code per flow (-1 = benign); None if unnamed."""

    column = next((name for name in ATTACK_NAME_COLUMNS if name in frame), None)
    if column is None or pd.api.types.is_numeric_dtype(frame[column]):
        return None
    names = frame[column].astype(str).str.strip()
    unnamed = frame[column].isna() | names.str.lower().isin(BENIGN_TOKENS)
    names = names.mask(unnamed, UNNAMED_ATTACK)
    attacks = labels == 1
    codes = np.full(len(frame), -1, dtype=np.int16)
    found, known = pd.factorize(names[attacks], sort=True)
    codes[attacks] = found
    return [str(name) for name in known], codes


def _numeric_features(
    frame: pd.DataFrame,
    label_column: str,
    dataset_name: str,
    requested_features: Sequence[str] | None = None,
) -> pd.DataFrame:
    frame = frame.copy()

    # Normalize the duration name across NetFlow releases.  Prefer the direct
    # duration feature; otherwise derive it before timestamps are removed.
    if "FLOW_DURATION" not in frame.columns:
        if "FLOW_DURATION_MILLISECONDS" in frame.columns:
            frame["FLOW_DURATION"] = frame["FLOW_DURATION_MILLISECONDS"]
        elif {
            "FLOW_START_MILLISECONDS",
            "FLOW_END_MILLISECONDS",
        }.issubset(frame.columns):
            start = pd.to_numeric(frame["FLOW_START_MILLISECONDS"], errors="coerce")
            end = pd.to_numeric(frame["FLOW_END_MILLISECONDS"], errors="coerce")
            frame["FLOW_DURATION"] = (end - start).clip(lower=0)

    if {"IN_BYTES", "IN_PKTS"}.issubset(frame.columns):
        in_bytes = pd.to_numeric(frame["IN_BYTES"], errors="coerce")
        in_packets = pd.to_numeric(frame["IN_PKTS"], errors="coerce")
        frame["BYTES_PER_PKT"] = in_bytes / (in_packets + 1e-5)

    excluded = set(EXCLUDED_COLUMNS) | set(LABEL_ALIASES) | {label_column}
    if requested_features is not None:
        candidates = [canonical_name(column) for column in requested_features]
        missing = sorted(set(candidates) - set(frame.columns))
        if missing:
            raise ValueError(
                f"{dataset_name}: predeclared model features are missing: {missing}"
            )
        forbidden = sorted(set(candidates) & excluded)
        if forbidden:
            raise ValueError(
                f"{dataset_name}: requested features contain identifiers or labels: "
                f"{forbidden}"
            )
    else:
        candidates = [column for column in frame.columns if column not in excluded]
    numeric: dict[str, pd.Series] = {}
    dropped: list[str] = []
    for column in candidates:
        converted = pd.to_numeric(frame[column], errors="coerce")
        original_nonmissing = int(frame[column].notna().sum())
        convertible = int(converted.notna().sum())
        ratio = convertible / max(original_nonmissing, 1)
        if ratio >= 0.99:
            numeric[column] = converted
        elif requested_features is not None:
            raise ValueError(
                f"{dataset_name}: predeclared feature {column!r} is only "
                f"{ratio:.1%} numeric; fix the source data instead of selecting "
                "features from observed values"
            )
        else:
            dropped.append(column)

    if dropped:
        warnings.warn(
            f"{dataset_name}: dropping nonnumeric columns {dropped}",
            RuntimeWarning,
            stacklevel=2,
        )
    if not numeric:
        raise ValueError(f"{dataset_name}: no numeric NetFlow features remain")

    result = pd.DataFrame(numeric, index=frame.index)
    result = result.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return result


@dataclass
class DomainSplit:
    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    train_record_ids: np.ndarray | None = None
    val_record_ids: np.ndarray | None = None
    test_record_ids: np.ndarray | None = None
    train_group_ids: np.ndarray | None = None
    val_group_ids: np.ndarray | None = None
    test_group_ids: np.ndarray | None = None

    @property
    def X_train(self) -> np.ndarray:  # compatibility with notebook notation
        return self.x_train

    @property
    def X_val(self) -> np.ndarray:
        return self.x_val

    @property
    def X_test(self) -> np.ndarray:
        return self.x_test


@dataclass
class AttackNames:
    """Attack name of each training and test flow, as positions in ``names``.

    Benign flows are -1. This is only for reporting results per attack; no
    model, method or threshold ever uses it.
    """

    names: list[str]
    train: np.ndarray
    test: np.ndarray


@dataclass
class PreparedData:
    domains: dict[str, DomainSplit]
    common_features: list[str]
    scaler: FeatureScaler
    source_files: dict[str, list[str]]
    rows_observed: dict[str, int]
    source_metadata: dict[str, list[dict[str, object]]]
    sample_fingerprints: dict[str, str]
    duplicates_removed: dict[str, int]
    feature_duplicates_removed: dict[str, int] = field(default_factory=dict)
    feature_overlap: dict[str, dict[str, float]] = field(default_factory=dict)
    split_rate_gaps: dict[str, dict[str, float]] = field(default_factory=dict)
    attack_names: dict[str, AttackNames] = field(default_factory=dict)

    @property
    def input_dim(self) -> int:
        return len(self.common_features)


def _stratified_indices(
    labels: np.ndarray,
    train_fraction: float,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    partitions: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    for label in (0, 1):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        count = len(indices)
        train_count = max(1, math.floor(count * train_fraction))
        val_count = max(1, math.floor(count * validation_fraction))
        if train_count + val_count >= count:
            # The earlier class-count validation guarantees at least three.
            train_count, val_count = count - 2, 1
        partitions["train"].append(indices[:train_count])
        partitions["val"].append(indices[train_count : train_count + val_count])
        partitions["test"].append(indices[train_count + val_count :])

    outputs: list[np.ndarray] = []
    for key in ("train", "val", "test"):
        joined = np.concatenate(partitions[key]).astype(np.int64, copy=False)
        rng.shuffle(joined)
        outputs.append(joined)
    return outputs[0], outputs[1], outputs[2]


def _make_group_ids(frame: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """Create stable record groups used to keep related flows in one split."""

    normalized = [canonical_name(column) for column in columns]
    missing = sorted(set(normalized) - set(frame.columns))
    if missing:
        raise ValueError(f"Configured group columns are missing: {missing}")
    pieces = [frame[column].fillna("<NA>").astype(str) for column in normalized]
    if normalized[:2] == ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"]:
        # Treat the two directions of the same endpoint pair as one conversation
        # group; otherwise A->B could be in training while B->A is in test.
        source = pieces[0].to_numpy(dtype=str)
        destination = pieces[1].to_numpy(dtype=str)
        first = np.where(source <= destination, source, destination)
        second = np.where(source <= destination, destination, source)
        pieces[:2] = [
            pd.Series(first, index=frame.index),
            pd.Series(second, index=frame.index),
        ]
    group = pieces[0]
    for piece in pieces[1:]:
        group = group.str.cat(piece, sep="|")
    return group.to_numpy(dtype=str)


def _stratified_group_indices(
    labels: np.ndarray,
    groups: np.ndarray,
    train_fraction: float,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split whole groups while approximately preserving size and class rate."""

    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups)
    if len(labels) != len(groups):
        raise ValueError("labels and groups have different lengths")
    unique_groups, group_number = np.unique(groups, return_inverse=True)
    if len(unique_groups) < 3:
        raise ValueError("At least three distinct groups are required")

    fractions = np.array(
        [
            train_fraction,
            validation_fraction,
            1.0 - train_fraction - validation_fraction,
        ],
        dtype=np.float64,
    )
    group_class_counts = np.zeros((len(unique_groups), 2), dtype=np.int64)
    np.add.at(group_class_counts, (group_number, labels), 1)
    group_sizes = group_class_counts.sum(axis=1)
    class_totals = group_class_counts.sum(axis=0)
    target_class_counts = fractions[:, None] * class_totals[None, :]
    target_row_counts = fractions * len(labels)
    target_rate = float(labels.mean())
    best: tuple[float, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None

    # A greedy group assignment is linear in the number of records and avoids
    # the very high cost of repeatedly constructing many StratifiedGroupKFold
    # folds on million-row corpora. Random restarts vary equal-sized group order;
    # the best legal assignment is retained.
    rng = np.random.default_rng(seed)
    # One greedy pass is sufficient for large corpora (and keeps runtime
    # linear); a few random tie-order restarts improve small teaching datasets.
    restart_count = 8 if len(unique_groups) <= 1_000 else 1
    for _ in range(restart_count):
        jitter = rng.random(len(unique_groups))
        order = np.lexsort((jitter, -group_sizes))
        assigned_class_counts = np.zeros((3, 2), dtype=np.float64)
        assigned_row_counts = np.zeros(3, dtype=np.float64)
        group_assignment = np.full(len(unique_groups), -1, dtype=np.int8)
        for current_group in order:
            costs = []
            for split_number in range(3):
                proposed_classes = assigned_class_counts.copy()
                proposed_rows = assigned_row_counts.copy()
                proposed_classes[split_number] += group_class_counts[current_group]
                proposed_rows[split_number] += group_sizes[current_group]
                class_error = np.square(
                    (proposed_classes - target_class_counts)
                    / np.maximum(target_class_counts, 1.0)
                ).sum()
                row_error = np.square(
                    (proposed_rows - target_row_counts)
                    / np.maximum(target_row_counts, 1.0)
                ).sum()
                costs.append(float(class_error + 0.25 * row_error))
            minimum = min(costs)
            choices = np.flatnonzero(np.isclose(costs, minimum))
            selected_split = int(rng.choice(choices))
            group_assignment[current_group] = selected_split
            assigned_class_counts[selected_split] += group_class_counts[current_group]
            assigned_row_counts[selected_split] += group_sizes[current_group]

        candidate = tuple(
            np.flatnonzero(group_assignment[group_number] == split_number).astype(
                np.int64, copy=False
            )
            for split_number in range(3)
        )
        if any(
            len(part) == 0
            or set(np.unique(labels[part]).tolist()) != {0, 1}
            or np.bincount(labels[part], minlength=2).min() < 2
            for part in candidate
        ):
            continue
        sizes = np.array([len(part) / len(labels) for part in candidate])
        rates = np.array([labels[part].mean() for part in candidate])
        score = float(np.abs(sizes - fractions).sum())
        score += float(0.25 * np.abs(rates - target_rate).sum())
        if best is None or score < best[0]:
            best = (score, candidate)

    if best is None:
        raise ValueError(
            "Could not form grouped train/validation/test partitions containing "
            "at least two rows from each class. Choose stronger group columns or "
            "increase the sample size."
        )
    rng = np.random.default_rng(seed)
    outputs = []
    for part in best[1]:
        result = part.copy()
        rng.shuffle(result)
        outputs.append(result)
    return outputs[0], outputs[1], outputs[2]


class FeatureScaler:
    """Feature transform with a publication-safe stateless option.

    ``fixed_log`` applies ``tanh(sign(x) * log1p(abs(x)) / 10)`` using no fitted
    data.  Therefore the preprocessing state is identical whether or not any
    domain exists.  Learned scalers remain available only for explicitly
    non-strict exploratory runs.
    """

    def __init__(self, kind: str, seed: int = 42):
        self.kind = kind
        self.seed = seed
        self.transformer = None

    def fit(self, values: np.ndarray) -> FeatureScaler:
        if self.kind in {"fixed_log", "none"}:
            return self
        try:
            from sklearn.preprocessing import (
                MinMaxScaler,
                QuantileTransformer,
                RobustScaler,
                StandardScaler,
            )
        except ImportError as exc:
            raise RuntimeError("scikit-learn is required for feature scaling") from exc

        if self.kind == "quantile":
            self.transformer = QuantileTransformer(
                n_quantiles=min(1_000, len(values)),
                output_distribution="uniform",
                random_state=self.seed,
                subsample=min(200_000, len(values)),
            )
        elif self.kind == "robust":
            self.transformer = RobustScaler(quantile_range=(5.0, 95.0))
        elif self.kind == "standard":
            self.transformer = StandardScaler()
        elif self.kind == "minmax":
            self.transformer = MinMaxScaler(feature_range=(-1.0, 1.0))
        else:
            raise ValueError(f"Unknown scaler: {self.kind}")
        self.transformer.fit(values)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.kind == "fixed_log":
            finite = np.nan_to_num(
                np.asarray(values, dtype=np.float64),
                nan=0.0,
                posinf=np.finfo(np.float64).max,
                neginf=-np.finfo(np.float64).max,
            )
            output = np.tanh(np.sign(finite) * np.log1p(np.abs(finite)) / 10.0)
        elif self.kind == "none":
            output = np.asarray(values)
        else:
            if self.transformer is None:
                raise RuntimeError("FeatureScaler must be fitted before transform")
            output = self.transformer.transform(values)
            if self.kind == "quantile":
                output = 2.0 * output - 1.0
            elif self.kind == "robust":
                output = np.clip(output / 4.0, -1.0, 1.0)
            elif self.kind == "minmax":
                output = np.clip(output, -1.0, 1.0)
        return np.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )


def _fit_rows(arrays: Iterable[np.ndarray], limit: int | None, seed: int) -> np.ndarray:
    combined = np.concatenate(list(arrays), axis=0)
    if limit is None or len(combined) <= limit:
        return combined
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(combined), size=limit, replace=False)
    return combined[indices]


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _source_file_metadata(
    files: Sequence[Path], include_sha256: bool
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for path in files:
        stat = path.stat()
        row: dict[str, object] = {
            "path": str(path),
            "size_bytes": int(stat.st_size),
            "modified_time_ns": int(stat.st_mtime_ns),
        }
        if include_sha256:
            row["sha256"] = _sha256_file(path)
        output.append(row)
    return output


def _sample_fingerprint(record_ids: np.ndarray, labels: np.ndarray) -> str:
    digest = hashlib.sha256()
    for record_id, label in zip(record_ids, labels, strict=True):
        digest.update(str(record_id).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(int(label)).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _row_keys(values: np.ndarray) -> np.ndarray:
    """Hashable per-row keys for exact feature-vector comparison."""

    contiguous = np.ascontiguousarray(values)
    return contiguous.view(np.dtype((np.void, contiguous.dtype.itemsize * contiguous.shape[1]))).ravel()


def _feature_overlap(
    values: np.ndarray, train_idx: np.ndarray, other_idx: np.ndarray
) -> float:
    """Fraction of ``other_idx`` rows whose feature vector also occurs in train."""

    if len(other_idx) == 0:
        return 0.0
    train_keys = set(_row_keys(values[train_idx]).tolist())
    other_keys = _row_keys(values[other_idx])
    return float(np.mean([key in train_keys for key in other_keys.tolist()]))


def prepare_data(
    config: DataConfig, output_dir: str | Path | None = None
) -> PreparedData:
    """Load all domains and produce reproducible, leakage-resistant splits."""

    config.validate()
    feature_frames: dict[str, pd.DataFrame] = {}
    labels_by_domain: dict[str, np.ndarray] = {}
    groups_by_domain: dict[str, np.ndarray] = {}
    record_ids_by_domain: dict[str, np.ndarray] = {}
    attacks_by_domain: dict[str, tuple[list[str], np.ndarray]] = {}
    attack_names: dict[str, AttackNames] = {}
    source_files: dict[str, list[str]] = {}
    rows_observed: dict[str, int] = {}
    source_metadata: dict[str, list[dict[str, object]]] = {}
    sample_fingerprints: dict[str, str] = {}
    duplicates_removed: dict[str, int] = {}
    feature_duplicates_removed: dict[str, int] = {}
    feature_overlap: dict[str, dict[str, float]] = {}
    split_rate_gaps: dict[str, dict[str, float]] = {}
    fingerprinted_sample_positions: dict[str, dict[str, np.ndarray]] = {}
    requested = (
        [canonical_name(name) for name in config.common_features]
        if config.common_features is not None
        else None
    )

    for spec in config.datasets:
        files = resolve_dataset_files(spec, config.allow_kaggle_download)
        limit = spec.sample_rows
        if limit is None:
            limit = config.sample_rows_per_dataset
        elif limit == 0:
            limit = None  # explicit per-dataset "no cap"
        raw = _uniform_sample_files(
            files,
            limit=limit,
            csv_chunk_rows=config.csv_chunk_rows,
            seed=_domain_seed(config.seed, spec.name, "row-sampling"),
            encoding=spec.encoding,
        )
        observed = int(raw.attrs.get("rows_observed", len(raw)))
        raw = _canonicalize_frame(raw)
        before_deduplication = len(raw)
        if config.drop_exact_duplicates:
            duplicate_columns = [
                column
                for column in raw.columns
                if column not in {"NF_SOURCE_FILE", "NF_SOURCE_ROW"}
            ]
            raw = raw.drop_duplicates(subset=duplicate_columns, keep="first")
            raw = raw.reset_index(drop=True)
        duplicates_removed[spec.name] = before_deduplication - len(raw)
        label_column = _find_label_column(raw, spec.label_column)
        labels, valid_mask = _binary_labels(
            raw[label_column],
            spec.name,
            require_zero_one_numeric=config.strict_protocol,
        )
        raw = raw.loc[valid_mask].reset_index(drop=True)
        if config.split_strategy == "group_stratified":
            groups = _make_group_ids(raw, config.group_columns)
        else:
            groups = np.array([f"row:{index}" for index in range(len(raw))])
        record_ids = (
            raw["NF_SOURCE_FILE"].astype(str) + "::" + raw["NF_SOURCE_ROW"].astype(str)
        ).to_numpy(dtype=str)
        features = _numeric_features(
            raw, label_column, spec.name, requested_features=requested
        )

        feature_frames[spec.name] = features
        labels_by_domain[spec.name] = labels
        groups_by_domain[spec.name] = groups
        record_ids_by_domain[spec.name] = record_ids
        attacks = _attack_names(raw, labels)
        if attacks is not None:
            attacks_by_domain[spec.name] = attacks
        source_files[spec.name] = [str(path) for path in files]
        rows_observed[spec.name] = observed
        source_metadata[spec.name] = _source_file_metadata(
            files, config.hash_source_files
        )
        sample_fingerprints[spec.name] = _sample_fingerprint(record_ids, labels)

    feature_sets = [set(frame.columns) for frame in feature_frames.values()]
    intersection = set.intersection(*feature_sets)
    if requested is not None:
        missing = {
            name: sorted(set(requested) - set(frame.columns))
            for name, frame in feature_frames.items()
        }
        missing = {name: columns for name, columns in missing.items() if columns}
        if missing:
            raise ValueError(f"Explicit common_features are missing: {missing}")
        common_features = requested
    else:
        # Preserve the first standardized dataset's feature ordering while
        # enforcing intersection membership across every domain.
        first = next(iter(feature_frames.values()))
        common_features = [column for column in first.columns if column in intersection]
    if len(common_features) < 2:
        by_domain = {
            name: list(frame.columns) for name, frame in feature_frames.items()
        }
        raise ValueError(
            "Fewer than two common numeric features remain across all datasets: "
            f"{by_domain}"
        )

    unscaled: dict[str, DomainSplit] = {}
    for spec in config.datasets:
        values = feature_frames[spec.name][common_features].to_numpy(
            dtype=np.float32, copy=True
        )
        labels = labels_by_domain[spec.name]
        groups = groups_by_domain[spec.name]
        record_ids = record_ids_by_domain[spec.name]
        # These positions index the exact record ordering hashed by
        # sample_fingerprint_sha256. They remain stable even if feature-level
        # duplicates are removed before the train/validation/test split.
        sample_positions = np.arange(len(values), dtype=np.int64)
        keep = np.ones(len(values), dtype=bool)
        if config.drop_feature_duplicates:
            key_frame = pd.DataFrame(values)
            key_frame["__label__"] = labels
            keep = ~key_frame.duplicated(keep="first").to_numpy()
            feature_duplicates_removed[spec.name] = int((~keep).sum())
            values, labels, groups, record_ids, sample_positions = (
                values[keep],
                labels[keep],
                groups[keep],
                record_ids[keep],
                sample_positions[keep],
            )
            if np.bincount(labels, minlength=2).min() < 3:
                raise ValueError(
                    f"{spec.name}: fewer than 3 rows per class remain after "
                    "feature-level deduplication"
                )
        else:
            feature_duplicates_removed[spec.name] = 0
        if config.split_strategy == "group_stratified":
            train_idx, val_idx, test_idx = _stratified_group_indices(
                labels,
                groups,
                config.train_fraction,
                config.validation_fraction,
                seed=_domain_seed(config.seed, spec.name, "data-split"),
            )
        else:
            train_idx, val_idx, test_idx = _stratified_indices(
                labels,
                config.train_fraction,
                config.validation_fraction,
                seed=_domain_seed(config.seed, spec.name, "data-split"),
            )
        if spec.name in attacks_by_domain:
            names, codes = attacks_by_domain[spec.name]
            codes = codes[keep]
            attack_names[spec.name] = AttackNames(
                names, codes[train_idx], codes[test_idx]
            )
        fingerprinted_sample_positions[spec.name] = {
            "train": sample_positions[train_idx],
            "validation": sample_positions[val_idx],
            "test": sample_positions[test_idx],
        }
        feature_overlap[spec.name] = {
            "validation_rows_with_feature_vector_in_train": _feature_overlap(
                values, train_idx, val_idx
            ),
            "test_rows_with_feature_vector_in_train": _feature_overlap(
                values, train_idx, test_idx
            ),
        }
        rates = {
            "train": float(labels[train_idx].mean()),
            "validation": float(labels[val_idx].mean()),
            "test": float(labels[test_idx].mean()),
        }
        split_rate_gaps[spec.name] = {
            "validation_minus_train": rates["validation"] - rates["train"],
            "test_minus_train": rates["test"] - rates["train"],
        }
        worst_gap = max(abs(gap) for gap in split_rate_gaps[spec.name].values())
        if worst_gap > config.split_rate_warning_threshold:
            warnings.warn(
                f"{spec.name}: attack rate differs by {worst_gap:.2f} between "
                f"train and validation/test ({rates}); a heavy-hitter endpoint "
                "group is probably dominating one split. Consider stronger "
                "group_columns or a different sample.",
                RuntimeWarning,
                stacklevel=2,
            )
        overlap_max = max(feature_overlap[spec.name].values())
        if overlap_max > 0.05 and not config.drop_feature_duplicates:
            warnings.warn(
                f"{spec.name}: {overlap_max:.1%} of held-out rows have a feature "
                "vector identical to a training row. Test utility is inflated and "
                "the membership attack is deflated; set drop_feature_duplicates=True "
                "or report this overlap alongside results.",
                RuntimeWarning,
                stacklevel=2,
            )
        unscaled[spec.name] = DomainSplit(
            name=spec.name,
            x_train=values[train_idx],
            y_train=labels[train_idx],
            x_val=values[val_idx],
            y_val=labels[val_idx],
            x_test=values[test_idx],
            y_test=labels[test_idx],
            train_indices=train_idx,
            val_indices=val_idx,
            test_indices=test_idx,
            train_record_ids=record_ids[train_idx],
            val_record_ids=record_ids[val_idx],
            test_record_ids=record_ids[test_idx],
            train_group_ids=groups[train_idx],
            val_group_ids=groups[val_idx],
            test_group_ids=groups[test_idx],
        )

    if config.scaler in {"fixed_log", "none"}:
        # A dummy array makes the no-op fit API explicit without ever combining
        # or inspecting domain values.
        scaler_rows = np.empty((0, len(common_features)), dtype=np.float32)
    else:
        scaler_rows = _fit_rows(
            (split.x_train for split in unscaled.values()),
            config.scaler_fit_rows,
            config.seed,
        )
    scaler = FeatureScaler(config.scaler, config.seed).fit(scaler_rows)
    domains: dict[str, DomainSplit] = {}
    for name, split in unscaled.items():
        domains[name] = DomainSplit(
            name=name,
            x_train=scaler.transform(split.x_train),
            y_train=split.y_train,
            x_val=scaler.transform(split.x_val),
            y_val=split.y_val,
            x_test=scaler.transform(split.x_test),
            y_test=split.y_test,
            train_indices=split.train_indices,
            val_indices=split.val_indices,
            test_indices=split.test_indices,
            train_record_ids=split.train_record_ids,
            val_record_ids=split.val_record_ids,
            test_record_ids=split.test_record_ids,
            train_group_ids=split.train_group_ids,
            val_group_ids=split.val_group_ids,
            test_group_ids=split.test_group_ids,
        )

    prepared = PreparedData(
        domains=domains,
        common_features=common_features,
        scaler=scaler,
        source_files=source_files,
        rows_observed=rows_observed,
        source_metadata=source_metadata,
        sample_fingerprints=sample_fingerprints,
        duplicates_removed=duplicates_removed,
        feature_duplicates_removed=feature_duplicates_removed,
        feature_overlap=feature_overlap,
        split_rate_gaps=split_rate_gaps,
        attack_names=attack_names,
    )

    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        feature_payload = {
            "feature_count": len(common_features),
            "features": common_features,
            "domain_feature_counts_before_intersection": {
                name: len(frame.columns) for name, frame in feature_frames.items()
            },
            "dropped_noncommon_features": {
                name: [
                    column for column in frame.columns if column not in common_features
                ]
                for name, frame in feature_frames.items()
            },
            "scaler": config.scaler,
            "feature_schema_scope": (
                "predeclared" if requested is not None else "observed_intersection"
            ),
            "transform_scope": (
                "stateless_data_independent"
                if config.scaler in {"fixed_log", "none"}
                else "fitted_combined_training_partitions_exploratory_only"
            ),
            "claim_scope": (
                "full_configured_model_pipeline"
                if config.scaler in {"fixed_log", "none"} and requested is not None
                else "model_weights_only"
            ),
        }
        (destination / "common_features.json").write_text(
            json.dumps(feature_payload, indent=2), encoding="utf-8"
        )

        manifest: dict[str, object] = {
            "seed": config.seed,
            "fractions": {
                "train": config.train_fraction,
                "validation": config.validation_fraction,
                "test": config.test_fraction,
            },
            "split_strategy": config.split_strategy,
            "group_columns": config.group_columns,
            "drop_exact_duplicates": config.drop_exact_duplicates,
            "drop_feature_duplicates": config.drop_feature_duplicates,
            "split_rate_warning_threshold": config.split_rate_warning_threshold,
            "domains": {},
        }
        domain_manifest = manifest["domains"]
        assert isinstance(domain_manifest, dict)
        for name, split in domains.items():
            domain_manifest[name] = {
                "rows_observed_before_sampling": rows_observed[name],
                "duplicates_removed_after_sampling": duplicates_removed[name],
                "feature_duplicates_removed": feature_duplicates_removed[name],
                "held_out_feature_vector_overlap_with_train": feature_overlap[name],
                "attack_rate_gap_vs_train": split_rate_gaps[name],
                "rows_after_sampling": int(
                    len(split.y_train) + len(split.y_val) + len(split.y_test)
                ),
                "source_files": source_files[name],
                "source_file_metadata": source_metadata[name],
                "sample_fingerprint_sha256": sample_fingerprints[name],
                "sample_fingerprint_scope": (
                    "post-sampling/post-exact-dedup/post-label-filter, "
                    "before feature-level deduplication"
                ),
                "split_index_reference": "post-feature-deduplication domain array",
                "fingerprinted_sample_position_reference": (
                    "positions in the record ordering hashed by sample_fingerprint_sha256"
                ),
                "splits": {
                    "train": {
                        "rows": len(split.y_train),
                        "attack_rate": float(split.y_train.mean()),
                    },
                    "validation": {
                        "rows": len(split.y_val),
                        "attack_rate": float(split.y_val.mean()),
                    },
                    "test": {
                        "rows": len(split.y_test),
                        "attack_rate": float(split.y_test.mean()),
                    },
                },
            }
            np.savez_compressed(
                destination / f"{_safe_name(name)}_split_indices.npz",
                train=split.train_indices,
                validation=split.val_indices,
                test=split.test_indices,
                train_fingerprinted_sample_positions=fingerprinted_sample_positions[name]["train"],
                validation_fingerprinted_sample_positions=fingerprinted_sample_positions[name]["validation"],
                test_fingerprinted_sample_positions=fingerprinted_sample_positions[name]["test"],
                train_labels=split.y_train,
                validation_labels=split.y_val,
                test_labels=split.y_test,
                train_record_ids=split.train_record_ids,
                validation_record_ids=split.val_record_ids,
                test_record_ids=split.test_record_ids,
                train_group_ids=split.train_group_ids,
                validation_group_ids=split.val_group_ids,
                test_group_ids=split.test_group_ids,
            )
        (destination / "split_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        try:
            import joblib

            # Saving the wrapper class directly is fragile when this code is
            # executed from a notebook because its module is ``__main__``.
            # The sklearn transformer itself is importable and portable.
            joblib.dump(
                {
                    "kind": scaler.kind,
                    "seed": scaler.seed,
                    "formula": (
                        "tanh(sign(x) * log1p(abs(x)) / 10)"
                        if scaler.kind == "fixed_log"
                        else None
                    ),
                    "transformer": scaler.transformer,
                },
                destination / "scaler.joblib",
            )
        except ImportError as exc:
            raise RuntimeError(
                "joblib (installed with scikit-learn) is required"
            ) from exc

    return prepared
