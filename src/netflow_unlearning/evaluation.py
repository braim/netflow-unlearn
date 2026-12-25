"""Utility metrics, gold-model similarity, and a same-domain MIA."""

from __future__ import annotations

import numpy as np

EPSILON = 1e-12

# Named, numeric pass/fail bands for the audit verdict below. These replace a
# single illustrative reference line with explicit thresholds on each axis,
# so a method can pass a privacy audit while failing a utility audit (or vice
# versa) instead of being judged by one plotted line. The three regimes are a
# starting point, not a derived operating point: tighten or loosen them
# against the bootstrap CI widths and seed-to-seed variance actually observed
# for a given deployment before treating a verdict as a certification.
AUDIT_TOLERANCE_REGIMES: dict[str, dict[str, float]] = {
    "strict": {"mia_auc_gap": 0.01, "retained_f1_gap": 0.02},
    "moderate": {"mia_auc_gap": 0.02, "retained_f1_gap": 0.05},
    "loose": {"mia_auc_gap": 0.05, "retained_f1_gap": 0.10},
}


def classification_metrics(
    y_true: np.ndarray, probabilities: np.ndarray
) -> dict[str, float]:
    """Return binary intrusion-detection metrics with attack as positive class."""

    try:
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            balanced_accuracy_score,
            confusion_matrix,
            f1_score,
            log_loss,
            precision_score,
            recall_score,
            roc_auc_score,
        )
    except ImportError as exc:
        raise RuntimeError("scikit-learn is required for evaluation") from exc

    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError(
            f"Expected N x 2 probabilities, received {probabilities.shape}"
        )
    if len(y_true) != len(probabilities):
        raise ValueError("Labels and probabilities have different lengths")
    probabilities = np.clip(probabilities, EPSILON, 1.0)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    positive = np.clip(probabilities[:, 1], EPSILON, 1.0 - EPSILON)
    predictions = (positive >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision_attack": float(
            precision_score(y_true, predictions, pos_label=1, zero_division=0)
        ),
        "recall_attack": float(
            recall_score(y_true, predictions, pos_label=1, zero_division=0)
        ),
        "f1_attack": float(f1_score(y_true, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, positive)),
        "average_precision": float(average_precision_score(y_true, positive)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "true_negative": float(tn),
        "false_positive": float(fp),
        "false_negative": float(fn),
        "true_positive": float(tp),
        "samples": float(len(y_true)),
        "attack_rate": float(np.mean(y_true)),
    }


def prediction_similarity(candidate: np.ndarray, gold: np.ndarray) -> dict[str, float]:
    """Measure functional closeness to a scratch leave-one-domain-out model."""

    candidate = np.clip(np.asarray(candidate, dtype=np.float64), EPSILON, 1.0)
    gold = np.clip(np.asarray(gold, dtype=np.float64), EPSILON, 1.0)
    if candidate.shape != gold.shape:
        raise ValueError(f"Prediction shapes differ: {candidate.shape} vs {gold.shape}")
    candidate /= candidate.sum(axis=1, keepdims=True)
    gold /= gold.sum(axis=1, keepdims=True)
    midpoint = 0.5 * (candidate + gold)
    js_per_row = 0.5 * np.sum(candidate * np.log(candidate / midpoint), axis=1)
    js_per_row += 0.5 * np.sum(gold * np.log(gold / midpoint), axis=1)
    return {
        "prediction_agreement": float(
            np.mean(candidate.argmax(axis=1) == gold.argmax(axis=1))
        ),
        "mean_abs_attack_probability_gap": float(
            np.mean(np.abs(candidate[:, 1] - gold[:, 1]))
        ),
        "root_mean_square_probability_gap": float(
            np.sqrt(np.mean((candidate[:, 1] - gold[:, 1]) ** 2))
        ),
        "mean_jensen_shannon_divergence": float(np.mean(js_per_row)),
    }



def linear_cka(candidate_features: np.ndarray, gold_features: np.ndarray) -> float:
    """Linear centered-kernel alignment between matched penultimate representations."""

    candidate = np.asarray(candidate_features, dtype=np.float64)
    gold = np.asarray(gold_features, dtype=np.float64)
    if candidate.ndim != 2 or gold.ndim != 2 or candidate.shape[0] != gold.shape[0]:
        raise ValueError("CKA expects two 2-D feature matrices with the same row count")
    if candidate.shape[0] < 2:
        return float("nan")
    if not np.isfinite(candidate).all() or not np.isfinite(gold).all():
        raise ValueError("CKA inputs must be finite")
    candidate = candidate - candidate.mean(axis=0, keepdims=True)
    gold = gold - gold.mean(axis=0, keepdims=True)
    # CKA is invariant to isotropic scaling. Normalize before products so
    # a small but nonconstant representation is not mistaken for collapse.
    candidate_scale = float(np.max(np.abs(candidate), initial=0.0))
    gold_scale = float(np.max(np.abs(gold), initial=0.0))
    if candidate_scale == 0.0 or gold_scale == 0.0:
        return float("nan")
    candidate = candidate / candidate_scale
    gold = gold / gold_scale
    cross = candidate.T @ gold
    candidate_self = candidate.T @ candidate
    gold_self = gold.T @ gold
    numerator = float(np.square(cross).sum())
    denominator = float(
        np.linalg.norm(candidate_self, ord="fro") * np.linalg.norm(gold_self, ord="fro")
    )
    if denominator <= 0.0:
        return float("nan")
    return float(np.clip(numerator / denominator, 0.0, 1.0))

def _single_audit_verdict(absolute_gap: float, tolerance: float) -> str:
    """Pass/fail a single axis against one explicit numeric tolerance."""

    if not np.isfinite(absolute_gap):
        return "undetermined"
    return "pass" if absolute_gap <= tolerance else "fail"


def audit_verdicts(
    absolute_mia_auc_gap: float, absolute_retained_f1_gap: float
) -> dict[str, str]:
    """Categorical privacy/utility/overall verdicts under each tolerance regime.

    A method that nearly matches the retrained reference's MIA AUC can still
    collapse retained-domain utility; judging only the privacy axis would
    call that a pass. Each regime therefore yields independent privacy and
    utility verdicts, plus an overall verdict that fails if either axis
    fails (or is undetermined if either axis has a non-finite gap).
    """

    verdicts: dict[str, str] = {}
    for regime, tolerances in AUDIT_TOLERANCE_REGIMES.items():
        privacy = _single_audit_verdict(absolute_mia_auc_gap, tolerances["mia_auc_gap"])
        utility = _single_audit_verdict(
            absolute_retained_f1_gap, tolerances["retained_f1_gap"]
        )
        if "undetermined" in (privacy, utility):
            overall = "undetermined"
        elif privacy == "pass" and utility == "pass":
            overall = "pass"
        else:
            overall = "fail"
        verdicts[f"audit_privacy_{regime}"] = privacy
        verdicts[f"audit_utility_{regime}"] = utility
        verdicts[f"audit_overall_{regime}"] = overall
    return verdicts


def matched_membership_indices(
    member_labels: np.ndarray,
    nonmember_labels: np.ndarray,
    max_samples_per_class: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    rng = np.random.default_rng(seed)
    member_parts = []
    nonmember_parts = []
    counts: dict[int, int] = {}
    for label in (0, 1):
        members = np.flatnonzero(member_labels == label)
        nonmembers = np.flatnonzero(nonmember_labels == label)
        count = min(len(members), len(nonmembers), max_samples_per_class)
        if count < 2:
            raise ValueError(
                f"Membership attack needs >=2 member/nonmember rows for class {label}"
            )
        member_parts.append(rng.choice(members, size=count, replace=False))
        nonmember_parts.append(rng.choice(nonmembers, size=count, replace=False))
        counts[label] = count
    member_indices = np.concatenate(member_parts)
    nonmember_indices = np.concatenate(nonmember_parts)
    rng.shuffle(member_indices)
    rng.shuffle(nonmember_indices)
    return member_indices, nonmember_indices, counts


# Backward-compatible private spelling used by early notebook versions.
_matched_membership_indices = matched_membership_indices


def _loss_attack_statistics(
    member_loss: np.ndarray,
    nonmember_loss: np.ndarray,
    fixed_fpr: float,
    member_weights: np.ndarray | None = None,
    nonmember_weights: np.ndarray | None = None,
) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score, roc_curve

    membership = np.concatenate(
        [np.ones(len(member_loss), dtype=np.int64),
         np.zeros(len(nonmember_loss), dtype=np.int64)]
    )
    score = np.concatenate([-member_loss, -nonmember_loss])
    weights = None
    if member_weights is not None or nonmember_weights is not None:
        if member_weights is None or nonmember_weights is None:
            raise ValueError("Provide both membership weight arrays or neither")
        weights = np.concatenate([member_weights, nonmember_weights])
    fpr, tpr, _ = roc_curve(membership, score, sample_weight=weights)
    valid = tpr[fpr <= fixed_fpr]
    return {
        "mia_loss_auc": float(roc_auc_score(membership, score, sample_weight=weights)),
        "mia_advantage": float(np.max(tpr - fpr)),
        "mia_tpr_at_fixed_fpr": float(valid.max()) if len(valid) else 0.0,
        "member_nonmember_loss_gap": float(
            np.average(nonmember_loss, weights=nonmember_weights)
            - np.average(member_loss, weights=member_weights)
        ),
    }


def _selected_membership_groups(
    member_group_ids: np.ndarray | None,
    nonmember_group_ids: np.ndarray | None,
    member_labels: np.ndarray,
    nonmember_labels: np.ndarray,
    member_indices: np.ndarray,
    nonmember_indices: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Validate full-split group IDs, then select exactly the audited records."""

    if (member_group_ids is None) != (nonmember_group_ids is None):
        raise ValueError("Provide both full-split group ID arrays or neither")
    if member_group_ids is None:
        return None, None
    selected = []
    for groups, labels, indices in (
        (member_group_ids, member_labels, member_indices),
        (nonmember_group_ids, nonmember_labels, nonmember_indices),
    ):
        groups = np.asarray(groups)
        if groups.ndim != 1 or len(groups) != len(labels):
            raise ValueError("Group ID arrays must align with the full label arrays")
        if any(value is None or str(value) in {"nan", "NaN", "<NA>"} for value in groups):
            raise ValueError("Membership group IDs must not contain missing values")
        selected.append(groups[indices].astype(str))
    return selected[0], selected[1]


def _group_blocks(groups: np.ndarray) -> list[np.ndarray]:
    """Return row indices for each observed cluster without quadratic scanning."""

    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    return list(np.split(order, np.cumsum(counts)[:-1]))


def _matched_class_weights(labels: np.ndarray, class_priors: np.ndarray) -> np.ndarray:
    """Reweight a cluster draw/attack half to the original matched label mix.

    A cluster is never broken or subsampled: all its rows share its draw
    multiplicity. Post-stratification prevents changing class prevalence from
    masquerading as a membership signal. Both classes must be represented.
    """

    counts = np.bincount(labels, minlength=2)
    if np.any(counts == 0):
        raise ValueError("Both classes are required for class-matched audit weights")
    return (len(labels) * class_priors / counts)[labels]


def _membership_bootstrap_intervals(
    member_loss: np.ndarray,
    nonmember_loss: np.ndarray,
    member_labels: np.ndarray,
    nonmember_labels: np.ndarray,
    fixed_fpr: float,
    repetitions: int,
    confidence_level: float,
    seed: int,
    member_groups: np.ndarray | None,
    nonmember_groups: np.ndarray | None,
    reference_losses: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, object]:
    """Cluster bootstrap when IDs exist; explicitly IID otherwise.

    Conversation clusters are drawn independently within each membership
    partition, with replacement. Candidate and gold use the same draws and
    class weights. Missing class coverage is counted, not silently replaced
    by a row bootstrap. Intervals require at least 20 valid draws and at least
    90% of requested draws; the status and accepted/rejected counts are saved.
    """

    paired = reference_losses is not None
    prefix = "mia_gap_bootstrap" if paired else "mia_bootstrap"
    keys = (["mia_auc_gap_to_retrained"] if paired else [
        "mia_loss_auc", "mia_advantage", "mia_tpr_at_fixed_fpr",
        "member_nonmember_loss_gap",
    ])
    result: dict[str, object] = {
        f"{key}_ci_{bound}": float("nan")
        for key in keys for bound in ("lower", "upper")
    }
    grouped = member_groups is not None
    if grouped != (nonmember_groups is not None):
        raise ValueError("Provide both selected group arrays or neither")
    result.update({
        f"{prefix}_unit": "conversation_group" if grouped else "iid_row",
        f"{prefix}_status": "disabled" if repetitions <= 0 else "pending",
        f"{prefix}_valid_repetitions": 0,
        f"{prefix}_invalid_class_coverage_repetitions": 0,
    })
    if repetitions <= 0:
        return result

    class_priors = np.bincount(member_labels, minlength=2) / len(member_labels)
    member_classes = [np.flatnonzero(member_labels == label) for label in (0, 1)]
    nonmember_classes = [np.flatnonzero(nonmember_labels == label) for label in (0, 1)]
    if any(len(indices) < 2 for indices in member_classes + nonmember_classes):
        result[f"{prefix}_status"] = "unavailable_insufficient_rows_per_class"
        return result
    if grouped:
        member_blocks = _group_blocks(member_groups)
        nonmember_blocks = _group_blocks(nonmember_groups)
        result[f"{prefix}_member_groups"] = len(member_blocks)
        result[f"{prefix}_nonmember_groups"] = len(nonmember_blocks)
        per_class_group_counts = [
            len(np.unique(groups[labels == label]))
            for groups, labels in ((member_groups, member_labels),
                                   (nonmember_groups, nonmember_labels))
            for label in (0, 1)
        ]
        if min(per_class_group_counts) < 2:
            result[f"{prefix}_status"] = "unavailable_insufficient_groups_per_class"
            return result

    rng = np.random.default_rng(seed)
    bootstrap = {key: [] for key in keys}
    invalid = 0
    for _ in range(repetitions):
        if grouped:
            member_draw = np.concatenate([
                member_blocks[index]
                for index in rng.integers(len(member_blocks), size=len(member_blocks))
            ])
            nonmember_draw = np.concatenate([
                nonmember_blocks[index]
                for index in rng.integers(len(nonmember_blocks), size=len(nonmember_blocks))
            ])
        else:
            member_draw = np.concatenate([
                rng.choice(indices, len(indices), replace=True) for indices in member_classes
            ])
            nonmember_draw = np.concatenate([
                rng.choice(indices, len(indices), replace=True) for indices in nonmember_classes
            ])
        member_draw_labels = member_labels[member_draw]
        nonmember_draw_labels = nonmember_labels[nonmember_draw]
        if min(np.bincount(member_draw_labels, minlength=2)) == 0 or min(
            np.bincount(nonmember_draw_labels, minlength=2)
        ) == 0:
            invalid += 1
            continue
        member_weights = _matched_class_weights(member_draw_labels, class_priors)
        nonmember_weights = _matched_class_weights(nonmember_draw_labels, class_priors)
        measured = _loss_attack_statistics(
            member_loss[member_draw], nonmember_loss[nonmember_draw], fixed_fpr,
            member_weights, nonmember_weights,
        )
        if paired:
            reference = _loss_attack_statistics(
                reference_losses[0][member_draw], reference_losses[1][nonmember_draw],
                fixed_fpr, member_weights, nonmember_weights,
            )
            measured = {"mia_auc_gap_to_retrained":
                        measured["mia_loss_auc"] - reference["mia_loss_auc"]}
        for key in keys:
            bootstrap[key].append(measured[key])
    valid_count = repetitions - invalid
    result[f"{prefix}_valid_repetitions"] = valid_count
    result[f"{prefix}_invalid_class_coverage_repetitions"] = invalid
    if valid_count < max(20, int(np.ceil(0.9 * repetitions))):
        result[f"{prefix}_status"] = "unavailable_insufficient_valid_repetitions"
        return result
    result[f"{prefix}_status"] = (
        "ok" if invalid == 0 else "conditional_on_both_classes_present"
    )
    tail = (1.0 - confidence_level) / 2.0
    for key, values in bootstrap.items():
        lower, upper = np.quantile(values, [tail, 1.0 - tail])
        result[f"{key}_ci_lower"] = float(lower)
        result[f"{key}_ci_upper"] = float(upper)
    return result


def _learned_output_attack(
    member_labels: np.ndarray,
    member_probabilities: np.ndarray,
    nonmember_labels: np.ndarray,
    nonmember_probabilities: np.ndarray,
    fixed_fpr: float,
    seed: int,
    member_groups: np.ndarray | None = None,
    nonmember_groups: np.ndarray | None = None,
) -> dict[str, object]:
    """Fit/evaluate the output attack on group-disjoint halves when IDs exist."""

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, roc_curve
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    labels = np.concatenate([member_labels, nonmember_labels]).astype(np.int64)
    probabilities = np.concatenate([member_probabilities, nonmember_probabilities])
    membership = np.concatenate([
        np.ones(len(member_labels), dtype=np.int64),
        np.zeros(len(nonmember_labels), dtype=np.int64),
    ])
    strata = 2 * membership + labels
    grouped = member_groups is not None
    if grouped != (nonmember_groups is not None):
        raise ValueError("Provide both selected group arrays or neither")
    result: dict[str, object] = {
        "mia_learned_auc": float("nan"),
        "mia_learned_advantage": float("nan"),
        "mia_learned_tpr_at_fixed_fpr": float("nan"),
        "mia_learned_attack_train_rows": 0,
        "mia_learned_attack_test_rows": 0,
        "mia_learned_split_unit": "conversation_group" if grouped else "iid_row",
        "mia_learned_status": "pending",
    }
    if grouped:
        # Membership prefixes avoid accidental collisions between unrelated
        # train/test group namespaces. Whole conversations stay in one half.
        groups = np.concatenate([
            np.char.add("member::", np.asarray(member_groups, dtype=str)),
            np.char.add("nonmember::", np.asarray(nonmember_groups, dtype=str)),
        ])
        if min(len(np.unique(groups[strata == s])) for s in range(4)) < 2:
            result["mia_learned_status"] = "unavailable_insufficient_groups_per_class"
            return result
        splitter = GroupShuffleSplit(n_splits=100, test_size=0.5, random_state=seed)
        legal_split = next((
            (train, test) for train, test in splitter.split(labels, groups=groups)
            if set(strata[train]) == {0, 1, 2, 3}
            and set(strata[test]) == {0, 1, 2, 3}
        ), None)
        if legal_split is None:
            result["mia_learned_status"] = "unavailable_no_group_disjoint_class_coverage"
            return result
        train_idx, test_idx = legal_split
        if set(groups[train_idx]) & set(groups[test_idx]):
            raise RuntimeError("Learned attack group split leaked a conversation")
        result["mia_learned_attack_train_groups"] = len(np.unique(groups[train_idx]))
        result["mia_learned_attack_test_groups"] = len(np.unique(groups[test_idx]))
        result["mia_learned_group_overlap"] = 0
    else:
        if min(np.bincount(strata, minlength=4)) < 2:
            result["mia_learned_status"] = "unavailable_insufficient_rows_per_class"
            return result
        train_idx, test_idx = train_test_split(
            np.arange(len(labels)), test_size=0.5, random_state=seed, stratify=strata,
        )

    true_confidence = probabilities[np.arange(len(labels)), labels]
    other_confidence = probabilities[np.arange(len(labels)), 1 - labels]
    loss = -np.log(np.clip(true_confidence, EPSILON, 1.0))
    entropy = -np.sum(probabilities * np.log(np.clip(probabilities, EPSILON, 1.0)), axis=1)
    margin = true_confidence - other_confidence
    features = np.column_stack([loss, true_confidence, entropy, margin])
    class_priors = np.bincount(member_labels, minlength=2) / len(member_labels)

    def audit_weights(indices: np.ndarray) -> np.ndarray:
        counts = np.bincount(strata[indices], minlength=4)
        target = np.tile(class_priors, 2) * 0.5
        return (len(indices) * target / counts)[strata[indices]]

    # Each half is reweighted to equal member/nonmember mass and the original
    # matched class mix; unequal cluster sizes cannot create a class-prior cue.
    attack = LogisticRegression(max_iter=1_000, random_state=seed)
    attack.fit(features[train_idx], membership[train_idx], sample_weight=audit_weights(train_idx))
    score = attack.predict_proba(features[test_idx])[:, 1]
    truth = membership[test_idx]
    weights = audit_weights(test_idx)
    fpr, tpr, _ = roc_curve(truth, score, sample_weight=weights)
    valid = tpr[fpr <= fixed_fpr]
    result.update({
        "mia_learned_auc": float(roc_auc_score(truth, score, sample_weight=weights)),
        "mia_learned_advantage": float(np.max(tpr - fpr)),
        "mia_learned_tpr_at_fixed_fpr": float(valid.max()) if len(valid) else 0.0,
        "mia_learned_attack_train_rows": len(train_idx),
        "mia_learned_attack_test_rows": len(test_idx),
        "mia_learned_status": "ok",
    })
    return result


def loss_membership_attack(
    member_labels: np.ndarray,
    member_probabilities: np.ndarray,
    nonmember_labels: np.ndarray,
    nonmember_probabilities: np.ndarray,
    max_samples_per_class: int,
    fixed_fpr: float,
    seed: int,
    bootstrap_repetitions: int = 1_000,
    confidence_level: float = 0.95,
    member_indices: np.ndarray | None = None,
    nonmember_indices: np.ndarray | None = None,
    member_group_ids: np.ndarray | None = None,
    nonmember_group_ids: np.ndarray | None = None,
) -> dict[str, object]:
    """Same-domain, class-matched loss MIA with explicit audit dependence.

    Full-split group arrays must align with the original label arrays. When
    supplied, intervals resample entire observed conversation clusters and the
    secondary learned attack holds out whole groups. Insufficient groups yield
    missing intervals/scores plus a status, never an implicit IID fallback.
    Without IDs the row-based audit remains available and is labelled IID.
    """

    if (member_indices is None) != (nonmember_indices is None):
        raise ValueError("Provide both matched index arrays or neither")
    if member_indices is None:
        member_idx, nonmember_idx, counts = matched_membership_indices(
            member_labels, nonmember_labels, max_samples_per_class, seed
        )
    else:
        member_idx = np.asarray(member_indices, dtype=np.int64)
        nonmember_idx = np.asarray(nonmember_indices, dtype=np.int64)
        if len(member_idx) != len(nonmember_idx):
            raise ValueError("Matched membership groups must have equal size")
        counts = {label: int(np.sum(member_labels[member_idx] == label)) for label in (0, 1)}
        if any(counts[label] != int(np.sum(nonmember_labels[nonmember_idx] == label))
               for label in (0, 1)):
            raise ValueError("Provided membership indices are not class matched")
    selected_member_labels = member_labels[member_idx]
    selected_nonmember_labels = nonmember_labels[nonmember_idx]
    member_groups, nonmember_groups = _selected_membership_groups(
        member_group_ids, nonmember_group_ids, member_labels, nonmember_labels,
        member_idx, nonmember_idx,
    )
    member_probs = np.clip(member_probabilities[member_idx], EPSILON, 1.0)
    nonmember_probs = np.clip(nonmember_probabilities[nonmember_idx], EPSILON, 1.0)
    member_loss = -np.log(member_probs[np.arange(len(member_idx)), selected_member_labels])
    nonmember_loss = -np.log(nonmember_probs[np.arange(len(nonmember_idx)), selected_nonmember_labels])
    result = {
        **_loss_attack_statistics(member_loss, nonmember_loss, fixed_fpr),
        "fixed_fpr": float(fixed_fpr),
        "member_mean_loss": float(member_loss.mean()),
        "nonmember_mean_loss": float(nonmember_loss.mean()),
        "samples_per_membership_group": float(len(member_loss)),
        "benign_samples_per_group": float(counts[0]),
        "attack_samples_per_group": float(counts[1]),
        "bootstrap_repetitions": int(bootstrap_repetitions),
        "confidence_level": float(confidence_level),
    }
    result.update(_membership_bootstrap_intervals(
        member_loss, nonmember_loss, selected_member_labels, selected_nonmember_labels,
        fixed_fpr, bootstrap_repetitions, confidence_level, seed + 97_409,
        member_groups, nonmember_groups,
    ))
    result.update(_learned_output_attack(
        selected_member_labels, member_probs, selected_nonmember_labels,
        nonmember_probs, fixed_fpr, seed + 271, member_groups, nonmember_groups,
    ))
    return result


def membership_auc(
    member_labels: np.ndarray,
    member_probabilities: np.ndarray,
    nonmember_labels: np.ndarray,
    nonmember_probabilities: np.ndarray,
) -> float:
    """AUC of the loss attack on already selected rows, without intervals."""

    from sklearn.metrics import roc_auc_score

    def negative_loss(labels: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
        return np.log(
            np.clip(probabilities[np.arange(len(labels)), labels], EPSILON, 1.0)
        )

    scores = np.concatenate([
        negative_loss(member_labels, member_probabilities),
        negative_loss(nonmember_labels, nonmember_probabilities),
    ])
    membership = np.repeat([1, 0], [len(member_labels), len(nonmember_labels)])
    return float(roc_auc_score(membership, scores))


def paired_loss_mia_auc_gap(
    member_labels: np.ndarray,
    candidate_member_probabilities: np.ndarray,
    reference_member_probabilities: np.ndarray,
    nonmember_labels: np.ndarray,
    candidate_nonmember_probabilities: np.ndarray,
    reference_nonmember_probabilities: np.ndarray,
    member_indices: np.ndarray,
    nonmember_indices: np.ndarray,
    fixed_fpr: float,
    bootstrap_repetitions: int,
    confidence_level: float,
    seed: int,
    member_group_ids: np.ndarray | None = None,
    nonmember_group_ids: np.ndarray | None = None,
) -> dict[str, object]:
    """Candidate-minus-gold AUC, sharing cluster draws and class weights."""

    member_indices = np.asarray(member_indices, dtype=np.int64)
    nonmember_indices = np.asarray(nonmember_indices, dtype=np.int64)
    selected_member_labels = member_labels[member_indices]
    selected_nonmember_labels = nonmember_labels[nonmember_indices]
    member_groups, nonmember_groups = _selected_membership_groups(
        member_group_ids, nonmember_group_ids, member_labels, nonmember_labels,
        member_indices, nonmember_indices,
    )

    def losses(probabilities: np.ndarray, indices: np.ndarray, labels: np.ndarray):
        selected = np.clip(probabilities[indices], EPSILON, 1.0)
        return -np.log(selected[np.arange(len(indices)), labels])

    candidate_member_loss = losses(candidate_member_probabilities, member_indices, selected_member_labels)
    reference_member_loss = losses(reference_member_probabilities, member_indices, selected_member_labels)
    candidate_nonmember_loss = losses(candidate_nonmember_probabilities, nonmember_indices, selected_nonmember_labels)
    reference_nonmember_loss = losses(reference_nonmember_probabilities, nonmember_indices, selected_nonmember_labels)
    candidate_auc = _loss_attack_statistics(candidate_member_loss, candidate_nonmember_loss, fixed_fpr)["mia_loss_auc"]
    reference_auc = _loss_attack_statistics(reference_member_loss, reference_nonmember_loss, fixed_fpr)["mia_loss_auc"]
    result = {"mia_auc_gap_to_retrained": candidate_auc - reference_auc}
    result.update(_membership_bootstrap_intervals(
        candidate_member_loss, candidate_nonmember_loss, selected_member_labels,
        selected_nonmember_labels, fixed_fpr, bootstrap_repetitions, confidence_level,
        seed, member_groups, nonmember_groups,
        reference_losses=(reference_member_loss, reference_nonmember_loss),
    ))
    return result
