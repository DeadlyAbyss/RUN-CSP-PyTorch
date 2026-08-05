from __future__ import annotations

from typing import Any

import numpy as np


PAPER_REPAIR = "paper_repair"
OFFICIAL_LEGACY = "official_legacy"
MAXIS_EVAL_MODES = (PAPER_REPAIR, OFFICIAL_LEGACY)


def normalize_maxis_eval_mode(mode: str | None) -> str:
    value = str(mode or PAPER_REPAIR).strip().lower()
    if value not in MAXIS_EVAL_MODES:
        raise ValueError(
            f"Unsupported MaxIS evaluation mode {mode!r}; "
            f"expected one of {MAXIS_EVAL_MODES}."
        )
    return value


def unique_undirected_edges(edge_index: Any, num_nodes: int) -> np.ndarray:
    """Return one deterministic row per undirected edge.

    Both ``[E, 2]`` clause arrays and ``[2, E]`` edge-index arrays are
    accepted. Duplicate reverse edges are removed. The first orientation and
    first occurrence are retained because the established Model 1/2 repair
    rule uses endpoint order as its final deterministic tie-break.
    """

    if edge_index is None:
        return np.zeros((0, 2), dtype=np.int64)
    edges = np.asarray(edge_index, dtype=np.int64)
    if edges.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if edges.ndim != 2:
        raise ValueError(f"edge_index must be rank 2, got shape {edges.shape}.")
    if edges.shape[1] == 2:
        pairs = edges
    elif edges.shape[0] == 2:
        pairs = edges.T
    else:
        raise ValueError(
            f"edge_index must have shape [E,2] or [2,E], got {edges.shape}."
        )

    result: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for raw_u, raw_v in pairs:
        u = int(raw_u)
        v = int(raw_v)
        if u < 0 or v < 0 or u >= num_nodes or v >= num_nodes:
            raise ValueError(
                f"Edge ({u}, {v}) is outside the valid node range [0, {num_nodes})."
            )
        key = (u, v) if u <= v else (v, u)
        if key in seen:
            continue
        seen.add(key)
        result.append((u, v))
    if not result:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(result, dtype=np.int64)


def _binary_assignment(assignment: Any) -> np.ndarray:
    values = np.asarray(assignment).reshape(-1)
    if not np.all((values == 0) | (values == 1)):
        raise ValueError("MaxIS assignment must contain only 0/1 values.")
    return values.astype(np.int8, copy=True)


def _graph_degrees(edges: np.ndarray, num_nodes: int) -> np.ndarray:
    degrees = np.zeros((num_nodes,), dtype=np.int64)
    for u, v in edges:
        degrees[int(u)] += 1
        if int(v) != int(u):
            degrees[int(v)] += 1
    return degrees


def count_maxis_conflict_edges(assignment: Any, edge_index: Any) -> int:
    selected = _binary_assignment(assignment).astype(bool, copy=False)
    edges = unique_undirected_edges(edge_index, selected.size)
    if edges.size == 0:
        return 0
    return int(np.count_nonzero(selected[edges[:, 0]] & selected[edges[:, 1]]))


def repair_maxis_assignment(
    assignment: Any,
    edge_index: Any,
    selected_probability: Any | None = None,
) -> dict[str, Any]:
    """Apply the established deterministic Model 1/2 MaxIS repair.

    The lower-probability endpoint of each conflicting edge is removed. If
    probabilities tie, the endpoint with the larger original graph degree is
    removed; a remaining tie is resolved by the retained edge orientation.
    Passing no probabilities is equivalent to tying every node probability.
    """

    raw = _binary_assignment(assignment)
    num_nodes = int(raw.size)
    edges = unique_undirected_edges(edge_index, num_nodes)
    if selected_probability is None:
        probability = np.zeros((num_nodes,), dtype=np.float64)
    else:
        probability = np.asarray(selected_probability, dtype=np.float64).reshape(-1)
        if probability.size != num_nodes:
            raise ValueError(
                "selected_probability must have one value per node: "
                f"expected {num_nodes}, got {probability.size}."
            )

    repaired = raw.copy()
    degrees = _graph_degrees(edges, num_nodes)
    for raw_u, raw_v in edges:
        u = int(raw_u)
        v = int(raw_v)
        if not (repaired[u] and repaired[v]):
            continue
        if u == v:
            repaired[u] = 0
        elif probability[u] < probability[v]:
            repaired[u] = 0
        elif probability[v] < probability[u]:
            repaired[v] = 0
        else:
            remove = u if degrees[u] >= degrees[v] else v
            repaired[remove] = 0

    raw_conflicts = count_maxis_conflict_edges(raw, edges)
    repaired_conflicts = count_maxis_conflict_edges(repaired, edges)
    if repaired_conflicts != 0:
        raise AssertionError(
            f"MaxIS repair produced an invalid set with {repaired_conflicts} conflicts."
        )
    return {
        "repaired_assignment": repaired.astype(np.int64, copy=False),
        "raw_selected_size": int(raw.sum()),
        "raw_conflict_edges": raw_conflicts,
        "repaired_size": int(repaired.sum()),
        "repaired_conflict_edges": repaired_conflicts,
    }


def _candidate_matrices(
    assignments: Any,
    selected_probabilities: Any | None,
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    assignment_array = np.asarray(assignments)
    if assignment_array.ndim != 3:
        raise ValueError(
            "assignments must have shape [attempts, nodes, iterations], "
            f"got {assignment_array.shape}."
        )
    if not np.all((assignment_array == 0) | (assignment_array == 1)):
        raise ValueError("MaxIS assignments must contain only 0/1 values.")
    attempts, num_nodes, iterations = map(int, assignment_array.shape)
    if attempts <= 0 or iterations <= 0:
        raise ValueError("MaxIS candidate tensor must contain attempts and iterations.")

    if selected_probabilities is None:
        probability_array = np.zeros_like(assignment_array, dtype=np.float64)
    else:
        probability_array = np.asarray(selected_probabilities)
        if probability_array.ndim == 4:
            if probability_array.shape[-1] < 2:
                raise ValueError("Probability tensor must contain the selected class.")
            probability_array = probability_array[..., 1]
        if probability_array.shape != assignment_array.shape:
            raise ValueError(
                "selected_probabilities must match assignments: "
                f"{probability_array.shape} != {assignment_array.shape}."
            )
        probability_array = probability_array.astype(np.float64, copy=False)

    candidate_assignments = (
        assignment_array.transpose(0, 2, 1)
        .reshape(attempts * iterations, num_nodes)
        .astype(bool, copy=True)
    )
    candidate_probabilities = (
        probability_array.transpose(0, 2, 1)
        .reshape(attempts * iterations, num_nodes)
    )
    return (
        candidate_assignments,
        candidate_probabilities,
        attempts,
        num_nodes,
        iterations,
    )


def _conflict_counts(
    selected: np.ndarray,
    edges: np.ndarray,
    edge_chunk_size: int = 1024,
) -> np.ndarray:
    counts = np.zeros((selected.shape[0],), dtype=np.int64)
    for start in range(0, edges.shape[0], edge_chunk_size):
        chunk = edges[start:start + edge_chunk_size]
        counts += np.count_nonzero(
            selected[:, chunk[:, 0]] & selected[:, chunk[:, 1]],
            axis=1,
        )
    return counts


def _repair_candidate_matrix(
    selected: np.ndarray,
    probabilities: np.ndarray,
    edges: np.ndarray,
    degrees: np.ndarray,
) -> np.ndarray:
    repaired = selected.copy()
    for raw_u, raw_v in edges:
        u = int(raw_u)
        v = int(raw_v)
        conflict = repaired[:, u] & repaired[:, v]
        if not np.any(conflict):
            continue
        if u == v:
            repaired[conflict, u] = False
            continue
        probability_u = probabilities[:, u]
        probability_v = probabilities[:, v]
        remove_u = (probability_u < probability_v) | (
            ~(probability_v < probability_u) & (degrees[u] >= degrees[v])
        )
        repaired[conflict & remove_u, u] = False
        repaired[conflict & ~remove_u, v] = False
    return repaired


def _paper_best_index(
    repaired_sizes: np.ndarray,
    raw_conflicts: np.ndarray,
    raw_sizes: np.ndarray,
    attempt_indices: np.ndarray,
    iteration_indices: np.ndarray,
) -> int:
    order = np.lexsort(
        (
            iteration_indices,
            attempt_indices,
            -raw_sizes,
            raw_conflicts,
            -repaired_sizes,
        )
    )
    return int(order[0])


def _legacy_best_index(
    legacy_scores: np.ndarray,
    attempt_indices: np.ndarray,
    iteration_indices: np.ndarray,
    iterations: int,
) -> tuple[int, int]:
    start = max(0, iterations - 10)
    eligible = np.flatnonzero(iteration_indices >= start)
    order = np.lexsort(
        (
            iteration_indices[eligible],
            attempt_indices[eligible],
            -legacy_scores[eligible],
        )
    )
    return int(eligible[int(order[0])]), start


def _candidate_payload(
    index: int,
    raw_assignments: np.ndarray,
    repaired_assignments: np.ndarray,
    raw_sizes: np.ndarray,
    raw_conflicts: np.ndarray,
    repaired_sizes: np.ndarray,
    repaired_conflicts: np.ndarray,
    attempt_indices: np.ndarray,
    iteration_indices: np.ndarray,
) -> dict[str, Any]:
    return {
        "raw_assignment": raw_assignments[index].astype(np.int64, copy=True),
        "repaired_assignment": repaired_assignments[index].astype(np.int64, copy=True),
        "best_attempt": int(attempt_indices[index]),
        "best_iteration": int(iteration_indices[index]),
        "raw_selected_size": int(raw_sizes[index]),
        "raw_conflict_edges": int(raw_conflicts[index]),
        "legacy_corrected_score": int(raw_sizes[index] - raw_conflicts[index]),
        "repaired_size": int(repaired_sizes[index]),
        "repaired_conflict_edges": int(repaired_conflicts[index]),
    }


def evaluate_maxis_candidates(
    assignments: Any,
    edge_index: Any,
    selected_probabilities: Any | None = None,
    evaluation_mode: str = PAPER_REPAIR,
    attempt_offset: int = 0,
) -> dict[str, Any]:
    """Repair and rank MaxIS candidates using a shared evaluation protocol."""

    mode = normalize_maxis_eval_mode(evaluation_mode)
    (
        raw_assignments,
        probabilities,
        attempts,
        num_nodes,
        iterations,
    ) = _candidate_matrices(assignments, selected_probabilities)
    edges = unique_undirected_edges(edge_index, num_nodes)
    degrees = _graph_degrees(edges, num_nodes)
    raw_sizes = raw_assignments.sum(axis=1, dtype=np.int64)
    raw_conflicts = _conflict_counts(raw_assignments, edges)
    repaired_assignments = _repair_candidate_matrix(
        raw_assignments,
        probabilities,
        edges,
        degrees,
    )
    repaired_sizes = repaired_assignments.sum(axis=1, dtype=np.int64)
    repaired_conflicts = _conflict_counts(repaired_assignments, edges)
    if np.any(repaired_conflicts):
        raise AssertionError(
            "Shared MaxIS evaluator produced at least one invalid repaired assignment."
        )

    attempt_indices = np.repeat(
        np.arange(attempts, dtype=np.int64) + int(attempt_offset),
        iterations,
    )
    iteration_indices = np.tile(np.arange(iterations, dtype=np.int64), attempts)
    paper_index = _paper_best_index(
        repaired_sizes,
        raw_conflicts,
        raw_sizes,
        attempt_indices,
        iteration_indices,
    )
    legacy_scores = raw_sizes - raw_conflicts
    legacy_index, legacy_start = _legacy_best_index(
        legacy_scores,
        attempt_indices,
        iteration_indices,
        iterations,
    )
    paper = _candidate_payload(
        paper_index,
        raw_assignments,
        repaired_assignments,
        raw_sizes,
        raw_conflicts,
        repaired_sizes,
        repaired_conflicts,
        attempt_indices,
        iteration_indices,
    )
    legacy = _candidate_payload(
        legacy_index,
        raw_assignments,
        repaired_assignments,
        raw_sizes,
        raw_conflicts,
        repaired_sizes,
        repaired_conflicts,
        attempt_indices,
        iteration_indices,
    )
    selected = paper if mode == PAPER_REPAIR else legacy
    window_start = 0 if mode == PAPER_REPAIR else legacy_start
    result = dict(selected)
    result.update({
        "assignment": selected["repaired_assignment"].copy(),
        "evaluation_mode": mode,
        "candidate_window": {
            "policy": "all_iterations" if mode == PAPER_REPAIR else "last_10_iterations",
            "start": int(window_start),
            "stop": int(iterations),
        },
        "candidate_count": int(
            attempts * iterations
            if mode == PAPER_REPAIR
            else attempts * (iterations - legacy_start)
        ),
        "paper_repair_best_size": int(paper["repaired_size"]),
        "paper_repair_best_raw_conflict_edges": int(paper["raw_conflict_edges"]),
        "paper_repair_best_raw_selected_size": int(paper["raw_selected_size"]),
        "paper_repair_best_attempt": int(paper["best_attempt"]),
        "paper_repair_best_iteration": int(paper["best_iteration"]),
        "official_legacy_best_score": int(legacy["legacy_corrected_score"]),
        "official_legacy_best_attempt": int(legacy["best_attempt"]),
        "official_legacy_best_iteration": int(legacy["best_iteration"]),
    })
    return result


def maxis_result_sort_key(result: dict[str, Any]) -> tuple[int, ...]:
    """Return a key whose maximum is the preferred result for its mode."""

    mode = normalize_maxis_eval_mode(result.get("evaluation_mode"))
    if mode == OFFICIAL_LEGACY:
        return (
            int(result["legacy_corrected_score"]),
            -int(result["best_attempt"]),
            -int(result["best_iteration"]),
        )
    return (
        int(result["repaired_size"]),
        -int(result["raw_conflict_edges"]),
        int(result["raw_selected_size"]),
        -int(result["best_attempt"]),
        -int(result["best_iteration"]),
    )
