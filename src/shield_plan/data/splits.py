"""Deterministic scenario split construction.

Scenario ids are ranked by SHA-256 of ``"<seed>:<scenario_id>"``. The ranking does not depend
on the Python or NumPy version, so the same ids always produce the same split.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

SPLIT_SEED = 2026


def rank_key(scenario_id: str, seed: int = SPLIT_SEED) -> str:
    return hashlib.sha256(f"{seed}:{scenario_id}".encode()).hexdigest()


def rank_scenarios(scenario_ids: Iterable[str], seed: int = SPLIT_SEED) -> list[str]:
    ids = sorted(set(scenario_ids))
    return sorted(ids, key=lambda s: (rank_key(s, seed), s))


def build_splits(
    scenario_ids: Iterable[str], sizes: Mapping[str, int], seed: int = SPLIT_SEED
) -> dict[str, list[str]]:
    """Assign the first ``sizes[name]`` ranked ids to each split, in the order of ``sizes``.

    Returned lists are sorted by scenario id. Raises if the ids are fewer than requested.
    """
    ranked = rank_scenarios(scenario_ids, seed)
    total = sum(sizes.values())
    if total > len(ranked):
        raise ValueError(f"requested {total} scenarios but only {len(ranked)} ids given")
    splits: dict[str, list[str]] = {}
    offset = 0
    for name, n in sizes.items():
        if n < 0:
            raise ValueError(f"split {name}: negative size")
        splits[name] = sorted(ranked[offset : offset + n])
        offset += n
    return splits


def check_disjoint(splits: Mapping[str, Iterable[str]]) -> None:
    seen: dict[str, str] = {}
    for name, ids in splits.items():
        for sid in ids:
            if sid in seen:
                raise ValueError(f"scenario {sid} appears in both {seen[sid]} and {name}")
            seen[sid] = name
