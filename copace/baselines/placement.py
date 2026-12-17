"""Translate compact pool-level GPU grants to physical slots."""

from collections import Counter, defaultdict
from types import SimpleNamespace as NS

from copace import require
from copace.scheduler.targets import WIDTHS


def place(allocation, nodes, table):
    """Compact physical placement. Prefer old physical slots for an unchanged grant.

    Multiples of a node fill whole nodes. Smaller powers of two nest within a
    node. Descending widths guarantee realizability for the elastic algorithms.
    """
    out = {n: [""] * w for n, (_, w) in nodes.items()}
    old = defaultdict(list)
    for n, row in table.items():
        for t, j in enumerate(row):
            if j:
                old[j].append((n, t))
    sizes = dict(nodes.values())

    def kept(j):
        g, w = allocation[j]
        return len(old[j]) == w and nodes[old[j][0][0]][0] == g

    def store(j, slots):
        for n, i in slots:
            if out[n][i]:
                raise ValueError("Double placement")
            out[n][i] = j

    pools = defaultdict(list)
    for n, (g, _) in nodes.items():
        pools[g].append(n)
    for j in sorted(
        allocation, key=lambda a: (-allocation[a][1], not kept(a), not bool(old[a]), a)
    ):
        g, w = allocation[j]
        if kept(j) and all(not out[n][t] for n, t in old[j]):
            store(j, old[j])
            continue
        cap = sizes[g]
        local = min(w, cap)
        overlap = Counter(n for n, i in old[j] if not out[n][i])
        # Pack partially occupied hosts ahead of fresh ones when reuse is equal.
        avail = [(n, row.count("")) for n in pools[g] if (row := out[n]).count("") >= local]
        avail.sort(key=lambda x: (-overlap[x[0]], x[1], x[0]))
        if len(avail) < w // local or w % local:
            raise ValueError("Unrealizable grant")
        for n, _ in avail[: w // local]:
            free = [(n, i) for i, owner in enumerate(out[n]) if not owner]
            free.sort(key=lambda x: (x not in old[j], x))
            store(j, free[:local])
    return out


def occupancy(table, nodes, context):
    require(table.keys() == nodes.keys(), context + "missing or extra hardware")
    layout = defaultdict(Counter)
    for n, (_, width) in nodes.items():
        slots = table[n]
        require(isinstance(slots, list) and len(slots) == width, context + n + " wrong width")
        for job in slots:
            require(isinstance(job, str), context + n + " invalid owner")
            if job:
                layout[job][n] += 1
    return layout


def grants(nodes, table):
    loc = occupancy(table, nodes, "new grant ")
    out, queue = {}, []
    for k, row in sorted(loc.items()):
        g = nodes[next(iter(row))][0]
        w = sum(row.values())
        require(
            w in WIDTHS and all(nodes[n][0] == g for n in row) and len(set(row.values())) == 1,
            "Invalid shape",
        )
        out[k] = g, w
        queue.append(
            NS(
                uuid=k,
                alias=k,
                resource_quota=NS(gpu_type=g, locality=tuple(row.values())),
                resource_alloc=NS(node_to_gpu_table={n: range(count) for n, count in row.items()}),
            )
        )
    return out, queue
