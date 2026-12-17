"""Fixed-width, throughput-maximizing admission for Gavel-TP."""

import warnings
from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def allocate(ready, rates, capacities, prev):
    """Arena Gavel throughput objective and fixed-width admission, aggregated by job type.

    Every running job must keep its requested number of GPUs, with at most three
    changes of GPU type per admission attempt. The new job must fit as well.
    A table miss is forbidden. The next distinct queued type can try on failure.
    """
    kinds = tuple(capacities)
    by_id = {j["job"]: (j["model_key"], j["requested_gpus"]) for j in ready}
    result = prev.copy()
    spare = sum(capacities.values()) - sum(n for g, n in prev.values())
    tried = set()
    for j in ready:
        uid = j["job"]
        if not spare:
            break
        mk, n = by_id[uid]
        if uid in result or n > spare or (mk, n) in tried:
            continue
        groups = defaultdict(list)
        for k, (g, w) in sorted(result.items()):
            groups[(*by_id[k], g)].append(k)
        groups[mk, n, ""].append(uid)
        desc = tuple(
            (m, w, old, len(ids), tuple(rates[m].get((g, w), 0.0) for g in kinds))
            for (m, w, old), ids in sorted(groups.items())
        )
        counts = _solve(desc, kinds, tuple(capacities.values()))
        if counts is None:
            tried.add((mk, n))
            continue
        new = {}
        for (m, w, old), row in zip(sorted(groups), counts, strict=True):
            ids = iter(groups[m, w, old])
            for g, count in zip(kinds, row, strict=True):
                for _ in range(count):
                    new[next(ids)] = (g, w)
            if next(ids, None) is not None:
                raise ValueError("Lost job")
        if new.keys() != result.keys() | {uid} or sum(result[k] != new[k] for k in result) > 3:
            raise ValueError("Admission invariant")
        result = new
        spare -= n
        tried.clear()
    return result


@lru_cache(maxsize=4096)
def _solve(desc, kinds, capacity):
    """Identical-job counts implement the binary objective without label symmetry."""
    m, k = len(desc), len(kinds)
    A = np.zeros((m + k + 1, m * k))
    lower, upper = np.zeros(len(A)), np.zeros(len(A))
    upper[m:-1], upper[-1] = capacity, 3
    coeff, bounds = np.zeros(m * k), np.zeros(m * k)
    for i, (_, n, old, count, speeds) in enumerate(desc):
        lower[i] = upper[i] = count
        for t, (g, v) in enumerate(zip(kinds, speeds, strict=True)):
            col = i * k + t
            A[i, col], A[m + t, col], A[-1, col] = 1, n, int(bool(old) and old != g)
            coeff[col], bounds[col] = -v, (count if v > 0 else 0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads.*")
        res = milp(
            coeff,
            integrality=1,
            bounds=Bounds(0, bounds),
            constraints=LinearConstraint(A, lower, upper),
            options=dict(threads=1, mip_rel_gap=0.0),
        )
    if res.status == 2:
        return None
    if not res.success:
        raise RuntimeError(res.message)
    x = np.rint(res.x).astype(int)
    if not (
        np.allclose(x, res.x, atol=1e-6, rtol=0)
        and np.all(x >= 0)
        and np.all(x <= bounds)
        and np.all(A @ x >= lower)
        and np.all(A @ x <= upper)
    ):
        raise RuntimeError("Invalid integral admission")
    return tuple(tuple(map(int, row)) for row in x.reshape(m, k))
