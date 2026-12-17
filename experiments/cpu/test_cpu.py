"""Audit the three published CPU datasets without torch, private paths or network access."""
import io
from contextlib import redirect_stdout
import json
import unittest

from copace.models.loader import calibration as simulator_calibration

from .analyze import report
from .clock import calibration
from .common import ARCHIVE, CLOCKS, DATA, read, sha
from .protocol import BATCH, calibration_matrix, matrix, route
from .routes import ROUTES, verify


class CPUArchiveTests(unittest.TestCase):
    def test_calibration(self):
        selection = read(DATA / "selection.json")
        self.assertEqual(sha(DATA / "jpeg_inventory.csv"), selection["inventory_sha256"])
        protocol = selection["clock_protocol"]
        rows = [json.loads(line) for line in CLOCKS.read_bytes().splitlines()]
        self.assertEqual(len(rows), 75)
        self.assertEqual([list(case) for case in calibration_matrix()], protocol["trials"])
        for trial, case in zip(rows, protocol["trials"], strict=True):
            self.assertEqual(trial["case"], case)
            roles = route(case, protocol["cpus"])
            for role, reader in zip(roles, trial["rank_data"], strict=True):
                rank, node, cpu, replicas, part, fields, meta = role
                self.assertEqual((reader["rank"], reader["node"], reader["affinity"],
                                  reader["fields"], reader["metadata"]),
                                 (rank, node, [cpu], fields, meta))
                self.assertEqual(reader["ids"], list(range(part, trial["n"], replicas)))
                self.assertEqual(reader["reads"], 0 if meta else len(reader["ids"]))
            self.assertEqual(trial["rate"], trial["n"] / trial["elapsed"])
        self.assertEqual(simulator_calibration(), calibration())
        self.assertEqual({k: v[0] for k, v in calibration().items()},
                         read(ARCHIVE / "measure/plan.json")["clocks"])

    def test_contention(self):
        self.assertEqual(len(matrix()), 72)
        self.assertTrue(all(n % (k * BATCH) == 0 for _, _, k, n in matrix()))
        with redirect_stdout(io.StringIO()):
            report(ARCHIVE, verify=True)

    def test_training(self):
        path = DATA / "training"
        proof = read(path / "summary.json")
        self.assertTrue(proof["verified"])
        self.assertEqual(sha(path / "summary.json"), read(DATA / "selection.json")["training_sha256"])
        for name, digest in proof["sha256"].items():
            self.assertEqual(sha(path / name), digest)
        logs = [json.loads(line) for line in (path / "steps.jsonl").read_bytes().splitlines()]
        ref = read(path / "reference.json")
        inputs = read(path / "inputs.json")
        self.assertEqual(len(inputs), 64)
        for sample, event in zip(inputs, ref["events"], strict=True):
            self.assertEqual((sample["id"], sample["label"]), (event["id"], event["label"]))
        params = {"0.2.weight", "0.2.bias", "1.weight", "1.bias"}
        target = [dict(loss=loss, gradients=params, state=params) for loss in ref["losses"]]
        table = verify(ROUTES, logs, target, ref["events"])
        self.assertEqual(table, proof["results"])
        self.assertEqual([item["total_jpeg_decodes"] for item in table], [64, 64, 64, 128, 64, 128])


if __name__ == "__main__":
    unittest.main()
