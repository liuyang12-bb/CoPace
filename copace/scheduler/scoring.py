"""Price placements using attainable progress after the reconfiguration fee."""

from math import fsum

from copace.models.loader import key

PERIOD = 300
HORIZON = 1200


def progress(remaining, single, rate, delay):
    """Next-round service as a fraction of outstanding work with one single-GPU round of smoothing."""
    if remaining <= 0 or rate <= 0 or single <= 0 or not 0 <= delay < PERIOD:
        raise ValueError("Invalid work, rate or delay")
    return min(remaining, (PERIOD - delay) * rate) / (remaining + PERIOD * single)


def gains(old, new, width, per_card):
    if width < 1:
        raise ValueError("Empty resource unit")
    return max(0.0, new - old) / (width if per_card else 1)


def eta(work, baseline, speed, fee, horizon=HORIZON):
    """Hold this allocation until the horizon, then revert to the old steady rate."""
    if min(work, baseline, speed) <= 0 or not 0 <= fee < horizon:
        raise ValueError("Invalid reference service")
    left = work - speed * (horizon - fee)
    return fee + work / speed if left <= 0 else horizon + left / baseline


def difference(old, new):
    if not old or new is None or old.keys() != new.keys():
        return None
    scores = []
    times = {}
    for uid, (work, top, before, cost) in old.items():
        w, t, after, fee = new[uid]
        if (work, top) != (w, t):
            raise ValueError("Inconsistent remaining work")
        scores.append(progress(w, t, after, fee) - progress(w, t, before, cost))
        times[uid] = eta(w, before, before, cost) - eta(w, before, after, fee)
    return fsum(scores), fsum(times.values()), times


def gpu_layout(p, table, removed=()):
    """Price the same physical slots and fees as layout without any CPU or AP prediction."""
    table.refresh()
    result = {}
    p.ap.stats["gpu_only_previews"] += 1
    for uid, ns in table.positions.items():
        if uid in removed or uid not in p.values:
            continue
        gpu = p.ri.node_pool[ns[0]].gpu_type
        widths = [table.counts[n][uid] for n in ns]
        changed = any(
            p.prior_slots[n][gid] != uid
            for n in ns
            for gid, slot in table.get(n).items()
            if slot["used_job_id"] == uid
        )
        mk = p.e.records[uid]["model_key"]
        dk = key(gpu, len(ns), widths[0])
        if min(widths) != max(widths) or dk not in p.rates[mk]:
            return None
        top, left, _, _ = p.values[uid]
        result[uid] = (left, top, p.rates[mk][dk][0], p.e.tune(sum(widths)) if changed else 0)
    return result


def layout(p, table, removed=()):
    if not p.ap.predict_host:
        return gpu_layout(p, table, removed)
    table.refresh()
    locations = {}
    for uid, ns in table.positions.items():
        if uid in removed or uid not in p.values:
            continue
        gpu = p.ri.node_pool[ns[0]].gpu_type
        changed = any(
            p.prior_slots[n][gid] != uid
            for n in ns
            for gid, slot in table.get(n).items()
            if slot["used_job_id"] == uid
        )
        locations[uid] = (gpu, [(n, table.counts[n][uid]) for n in ns], changed)
    plan = p.ap.assign(locations, False)
    if plan is None:
        return None
    result = {}
    for uid, (v, alloc, _) in plan.items():
        top, left, _, _ = p.values[uid]
        fee = p.e.tune(sum(a[1] for a in alloc)) if locations[uid][2] else 0
        result[uid] = (left, top, v.speed, fee)
    return result


def preview(p, table, removed):
    values = layout(p, table, removed)
    return None if values is None else fsum(progress(*x) for x in values.values())
