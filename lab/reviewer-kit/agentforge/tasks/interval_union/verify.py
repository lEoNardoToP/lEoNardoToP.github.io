import importlib.util
from contextlib import redirect_stdout
import os
import json
from pathlib import Path
import sys
import unittest

# The independent controller supplies a builtin-only RPC proxy. Local fixture
# calibration keeps direct imports explicit; generated code never enters the
# controller interpreter when remote mode is selected.
try:
    remote = sys.modules.get("_agentforge_remote")
    if remote is not None:
        candidate = remote.load()
    else:
        sys.path.insert(0, str(Path.cwd()))
        spec = importlib.util.spec_from_file_location("candidate", Path.cwd() / "candidate.py")
        candidate = importlib.util.module_from_spec(spec)
        sys.modules["candidate"] = candidate
        with open(os.devnull, "w", encoding="utf-8") as sink:
            with redirect_stdout(sink):
                spec.loader.exec_module(candidate)
except BaseException as error:
    # An invalid candidate module is a scored submission failure, not a
    # broken verifier. Catch SystemExit as well as ordinary import exceptions.
    # Emit only the exception type: candidate messages can include secrets.
    print(f"Submission import failed: {type(error).__name__}", file=sys.stderr)
    print("AGENTFORGE_RESULT=" + json.dumps(
        {"total": 1, "passed": 0, "failures": ["submission_import"]}))
    sys.exit(1)
class Checks(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(candidate.merge_intervals([]), [])
    def test_touching(self):
        self.assertEqual(candidate.merge_intervals([(3,5),(1,3)]), [(1,5)])
    def test_nested(self):
        self.assertEqual(candidate.merge_intervals([(1,10),(2,4),(3,8)]), [(1,10)])
    def test_disjoint(self):
        self.assertEqual(candidate.merge_intervals([(8,9),(-4,-1),(2,2)]), [(-4,-1),(2,2),(8,9)])
    def test_no_mutation(self):
        data = [(4,8),(1,2)]
        candidate.merge_intervals(data)
        self.assertEqual(data, [(4,8),(1,2)])
    def test_invalid(self):
        for data in [[(4,1)], [(True,2)], [(1,2,3)], [('a',2)], [None]]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                candidate.merge_intervals(data)
    def test_seeded_coverage(self):
        import random
        rng = random.Random(711)
        for _ in range(100):
            intervals = [tuple(sorted((rng.randint(-20,20),rng.randint(-20,20)))) for _ in range(12)]
            out = candidate.merge_intervals(intervals)
            self.assertTrue(all(a[1] < b[0] for a,b in zip(out,out[1:])))
            for point in range(-20,21):
                self.assertEqual(any(a<=point<=b for a,b in intervals), any(a<=point<=b for a,b in out))

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    # Candidate functions may also print during behavior checks. Suppress
    # Python-level stdout only while tests execute; unittest diagnostics
    # still go to stderr and the canonical footer is printed afterward.
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink):
            result = unittest.TextTestRunner(verbosity=2).run(suite)
    failures = sorted({case.id().split(" (")[0].split(".")[-1] for case, _ in result.failures + result.errors})
    print("AGENTFORGE_RESULT=" + json.dumps({"total": result.testsRun,
        "passed": result.testsRun - len(failures), "failures": failures}))
    sys.exit(0 if result.wasSuccessful() else 1)
