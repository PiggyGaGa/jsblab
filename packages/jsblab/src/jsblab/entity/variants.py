"""Backend-independent batch allocation retained from mjlab entity/variants.py.

Only weighted instance allocation is retained for future mixed-aircraft
batches. MuJoCo articulated topology validation, mesh/physics compilation
and Warp model construction are excluded.
"""

from __future__ import annotations


def allocate_worlds(
    weights: tuple[float, ...],
    nworld: int,
) -> list[int]:
    """Assign worlds proportionally by weight (largest-remainder method).

    Returns a list of length *nworld* containing variant indices. Weights
    must be non-negative with at least one positive entry.
    """
    if any(w < 0 for w in weights):
        raise ValueError(f"weights must be non-negative, got {weights}.")
    total = sum(weights)
    if total <= 0:
        raise ValueError(f"weights must have a positive sum, got {weights}.")
    quotas = [(w / total) * nworld for w in weights]
    floors = [int(q) for q in quotas]
    remainders = sorted(
        ((quotas[i] - floors[i], i) for i in range(len(weights))),
        key=lambda x: -x[0],
    )
    allocated = sum(floors)
    for j in range(nworld - allocated):
        floors[remainders[j][1]] += 1
    assignment: list[int] = []
    for idx, count in enumerate(floors):
        assignment.extend([idx] * count)
    return assignment
