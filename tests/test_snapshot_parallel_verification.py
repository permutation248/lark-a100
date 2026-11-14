"""Concurrent byte checks must finish, propagate failure and retain its order."""

import copy
from pathlib import Path
import tempfile
from threading import Event, Lock
import unittest
from unittest.mock import patch

from reproduction.paper_results import snapshot_archives as storage


class ParallelVerificationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="lark-parallel-byte-checks-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.snapshot = self.root / "snapshot"
        self.snapshot.mkdir()
        self.content = {"evidence/a.bin": bytes(range(256)) * 2,
                        "evidence/code.py": b"raise RuntimeError('captured code is data')\n",
                        "evidence/empty": b""}
        self.layout = storage.build_parts(self.snapshot, self.content, chunk_bytes=128, tar_bytes=2048)

    def test_late_physical_hash_failure_prevents_all_materialization(self):
        first, last = self.layout["archives"][0]["path"], self.layout["archives"][-1]["path"]
        self.assertNotEqual(first, last)
        second_started = Event()
        mutex = Lock()
        active = maximum = 0
        actual_digest = storage.file_digest

        def checked_digest(path):
            nonlocal active, maximum
            with mutex:
                active += 1
                maximum = max(maximum, active)
            try:
                if path.name == first:
                    if not second_started.wait(5):
                        raise TimeoutError("second physical verifier never started")
                else:
                    second_started.set()
                value = actual_digest(path)
                return "0" * 64 if path.name == last else value
            finally:
                with mutex:
                    active -= 1

        target = self.root / "refused"
        target.mkdir()
        with patch.object(storage, "file_digest", side_effect=checked_digest), \
                self.assertRaisesRegex(ValueError, "Archive bytes differ"):
            storage.unpack_parts(self.snapshot, self.layout, target)
        self.assertEqual(maximum, 2)
        self.assertEqual(list(target.iterdir()), [])

    def test_parallel_readback_checks_every_result_and_preserves_first_failure(self):
        actual_verify = storage.verify_materialized_file
        for first_is_bad in (False, True):
            with self.subTest(first_is_bad=first_is_bad):
                layout = copy.deepcopy(self.layout)
                layout["logical_files"]["evidence/code.py"]["sha256"] = "0" * 64
                if first_is_bad:
                    layout["logical_files"]["evidence/a.bin"]["sha256"] = "0" * 64
                target = self.root / str(first_is_bad)
                target.mkdir()
                second_finished = Event()
                mutex = Lock()
                active = maximum = 0

                def checked_verify(path, row, fragments):
                    nonlocal active, maximum
                    with mutex:
                        active += 1
                        maximum = max(maximum, active)
                    try:
                        self.assertTrue(all((target / name).is_file() for name in self.content))
                        if path.name == "a.bin" and not second_finished.wait(5):
                            raise TimeoutError("second logical verifier never finished")
                        try:
                            return actual_verify(path, row, fragments)
                        except ValueError as error:
                            raise ValueError(str(error) + ": " + path.name) from error
                    finally:
                        if path.name == "code.py":
                            second_finished.set()
                        with mutex:
                            active -= 1

                expected = "a.bin" if first_is_bad else "code.py"
                with patch.object(storage, "READBACK_BATCH_BYTES", 1), \
                        patch.object(storage, "verify_materialized_file", side_effect=checked_verify), \
                        self.assertRaisesRegex(ValueError, "Reassembled logical evidence differs: " + expected):
                    storage.unpack_parts(self.snapshot, layout, target)
                self.assertEqual(maximum, 2)


if __name__ == "__main__":
    unittest.main()
