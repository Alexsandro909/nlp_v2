import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from paragraph_provenance.batch_generation import BatchGenerator, SpendCapExceeded, SubmissionUncertain
from paragraph_provenance.generation import GenerationRequest, WritingContext
from paragraph_provenance.generation_config import GenerationConfig
from tests.support import ClaudeBatchStub


class BatchGenerationTests(unittest.TestCase):
    def test_lost_create_response_can_be_reconciled_without_resubmitting(self):
        context = WritingContext("synthetic:1:0", "Write about libraries.", ())
        request = GenerationRequest(
            context, 20, "Claude", "claude-sonnet-5-5", "plain", 0.5, "synthetic:1:0:Claude",
        )
        provider = ClaudeBatchStub()
        provider.interrupt_create = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generation.sqlite3"
            generator = BatchGenerator(ledger_path=path, clients={"Claude": provider})
            with self.assertRaises(SubmissionUncertain) as error:
                generator.generate([request])
            local_job_id = error.exception.job_id
            resumed = BatchGenerator(ledger_path=path, clients={"Claude": provider})
            with self.assertRaises(SubmissionUncertain):
                resumed.generate([request])
            resumed.resume_submission(local_job_id, "1")
            returned = resumed.generate([request])
            self.assertAlmostEqual(returned[request.request_id].cost_usd, 0.0002)
            self.assertEqual(len(provider.batches), 1)

    def test_cost_from_a_previous_run_counts_against_the_other_provider(self):
        config = GenerationConfig()
        claude, openai = "claude-sonnet-5-5", "gpt-6-luna"
        config.models[claude] = replace(config.models[claude], input_rate=20_000_000)
        config.models[openai] = replace(config.models[openai], input_rate=16_000_000)
        context = WritingContext("synthetic:1:0", "Write about libraries.", ())
        first = GenerationRequest(context, 20, "Claude", claude, "plain", 0.5, "synthetic:1:0:Claude")
        second = GenerationRequest(context, 20, "ChatGPT", openai, "plain", 0.5, "synthetic:1:0:ChatGPT")
        provider = ClaudeBatchStub(input_tokens=600)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generation.sqlite3"
            generator = BatchGenerator(config, ledger_path=path, clients={"Claude": provider})
            self.assertEqual(generator.generate([first])[first.request_id].cost_usd, 12.0001)

            resumed = BatchGenerator(config, ledger_path=path, clients={})
            self.assertLess(resumed.estimate_cost([second]), 20)
            with self.assertRaises(SpendCapExceeded):
                resumed.generate([second])

    def test_resume_retrieves_inflight_batch_and_reuses_completed_output(self):
        def request(index):
            context_id = f"synthetic:{index}:0"
            return GenerationRequest(
                WritingContext(context_id, "Write about libraries.", ()), 20,
                "Claude", "claude-sonnet-5-5", "plain", 0.5, f"{context_id}:Claude",
            )

        first, second = request(1), request(2)
        provider = ClaudeBatchStub()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generation.sqlite3"
            generator = BatchGenerator(ledger_path=path, clients={"Claude": provider})
            original = generator.generate([first])
            provider.interrupt_poll = True
            with self.assertRaisesRegex(RuntimeError, "Rerun to resume"):
                generator.generate([first, second])

            resumed = BatchGenerator(ledger_path=path, clients={"Claude": provider})
            returned = resumed.generate([first, second])
            self.assertEqual(returned[first.request_id], original[first.request_id])
            self.assertEqual(returned[second.request_id].text, "The library lends gardening tools.")
            self.assertAlmostEqual(returned[second.request_id].cost_usd, 0.0002)
            self.assertEqual(returned[second.request_id].date, "2026-01-01T00:00:00+00:00")
            self.assertEqual(len(provider.batches), 2)
            self.assertEqual(resumed.estimate_cost([first, second]), 0)
            self.assertNotIn("temperature", provider.batches[0][0]["params"])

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
