"""Small deterministic checks. The CLI's --verify option checks complete decisions."""

from collections import Counter
from unittest import TestCase

from copace import ROOT, gpu_rates, topology
from copace.config import EXPERIMENTS, cases, select
from copace.input import custom
from copace.metrics import summarize
from copace.models.host import HostModel, advance
from copace.models.loader import Model, calibration, candidates, readers
from copace.scheduler.queue import scan
from copace.scheduler.scoring import progress


class SimulatorTests(TestCase):
    def test_inventory(self):
        self.assertEqual([len(list(cases(k))) for k in EXPERIMENTS], [280, 168, 128, 48])
        w1, w2 = select("main", "W1", "copace"), select("main", "W2", "Joint")
        self.assertEqual(w1.folder, w2.folder)
        self.assertEqual(w1.beta, 2 * w2.beta)
        self.assertNotEqual(w1.folder, select("confirmation", "W1", "copace").folder)
        with self.assertRaises(ValueError):
            select("main", "W1", "copace", 62401)
        self.assertEqual(custom(ROOT / "examples/tiny", "copace", False).beta, 0.25)
        cards = Counter()
        for gpu, width in topology().values():
            cards[gpu] += width
        self.assertEqual(cards, dict(a100=32, v100=32, a40=32, a10=32))

    def test_hardware_and_aps(self):
        self.assertTrue(all(item[1] for row in gpu_rates(True).values() for item in row.values()))
        self.assertEqual(sum(len(v) > 1 for v in candidates().values()), 27)
        self.assertEqual(readers("ends", (2, 2, 1), 2, 2), ((2, 2), 2))
        self.assertEqual(readers("ends", (1, 2, 2), 2, 2), ((1, 1), 2))
        self.assertEqual(readers("ends", None, 2, 2), ((2, 2), 4))
        self.assertTrue(all(a > 0 for a, b in calibration().values()))

    def test_choice_and_plan_lock(self):
        model = Model(0.125, gpu_rates(), HostModel())
        changes = 0
        for (mk, dk), plans in model.table.items():
            if mk not in model.rates or dk not in model.rates[mk]:
                continue
            n = int(dk.split("_")[-2])
            budgets = ((n, 6 * n, 62.5 * n),) * int(dk.split("_")[0])
            args = mk, "cpu_sensitive", dk, budgets
            fixed = model.choose(*args, False)
            joint = model.choose(*args, True)
            self.assertGreaterEqual(joint.speed + 1e-10, fixed.speed)
            self.assertEqual(model.choose(*args, True, fixed.ap).speed, fixed.speed)
            changes += joint.ap != fixed.ap
        self.assertGreater(changes, 0)

    def test_queue_levels(self):
        names = ["a", "b", "c"]
        attempts, _ = scan(
            names,
            dict(a=1, b=1, c=2),
            "short",
            dict(a=3, b=2, c=1).get,
            lambda j: j != "b",
            lambda: None,
        )
        self.assertEqual(attempts, [["b", False], ["a", True]])

    def test_accounting(self):
        self.assertEqual(advance(700, 2, 300, 40), (180, 0))
        self.assertEqual(advance(25, 10, 300, 0), (0, 0))
        self.assertLess(progress(1000, 2, 3, 40), progress(1000, 2, 3, 0))
        rows = [dict(job=i, jct_s=i, queue_s=0) for i in range(1, 21)]
        self.assertEqual(summarize(rows)["p95_jct_s"], 19)
