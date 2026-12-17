"""Tabulated CPU/cache response and the iteration ledger."""

from bisect import bisect_right
from collections import Counter

from copace import DATA, read_json


class HostModel:
    def __init__(self):
        self.catalog = read_json(DATA / "profiles/host.json")
        self.cpu, self.ram = 6, 62.5
        self.lookups = Counter()

    def node_share(self, node_cards, occupied, local_cards):
        if not 0 < local_cards <= occupied <= node_cards:
            raise ValueError("Invalid node occupancy")
        weight = local_cards * node_cards / occupied
        return weight * self.cpu, weight * self.ram

    def fraction(self, template, cpu_per_gpu, ram_per_gpu):
        i = bisect_right(self.catalog["cpu_per_gpu"], cpu_per_gpu + 1e-9) - 1
        j = bisect_right(self.catalog["ram_gb_per_gpu"], ram_per_gpu + 1e-9) - 1
        if i < 0 or j < 0:
            raise ValueError(f"Missing host support for {(template, cpu_per_gpu, ram_per_gpu)}")
        self.lookups["above_last_tabulated_row_or_column"] += (
            cpu_per_gpu > self.catalog["cpu_per_gpu"][-1] + 1e-9
            or ram_per_gpu > self.catalog["ram_gb_per_gpu"][-1] + 1e-9
        )
        self.lookups["supported"] += 1
        return self.catalog["templates"][template]["fractions"][i][j]


def advance(remaining, effective_rate, interval, debt):
    lost = min(interval, debt)
    remaining = max(0.0, remaining - effective_rate * (interval - lost))
    if remaining < 1e-7:
        remaining = 0.0
    return remaining, debt - lost
