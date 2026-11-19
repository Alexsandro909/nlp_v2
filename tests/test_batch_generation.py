import tempfile
import unittest
from pathlib import Path

from paragraph_provenance.batch_generation import BatchGenerator, SpendCapExceeded
from paragraph_provenance.generation import GenerationRequest, WritingContext


class BatchGenerationTests(unittest.TestCase):
    def test_refuses_over_cap_before_contacting_either_provider(self):
        context = WritingContext("synthetic:1:0", "Write about libraries.", ())
        requests = [
            GenerationRequest(context, 10_000, "Claude", "claude-sonnet-5-5",
                              "plain", 0.5, f"synthetic:{index}:0:Claude")
            for index in range(150)
        ]
        with tempfile.TemporaryDirectory() as directory:
            generator = BatchGenerator(ledger_path=Path(directory) / "generation.sqlite3",
                                       clients={})
            with self.assertRaises(SpendCapExceeded):
                generator.generate(requests)
