import json
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from threading import Event
from unittest.mock import patch

from paragraph_provenance.batch_generation import BatchGenerator, SpendCapExceeded, SubmissionUncertain
from paragraph_provenance.corpus import KnownHumanDocument
from paragraph_provenance.dataset import DatasetConfig, FrozenDataset, build_dataset
from paragraph_provenance.generation import GeneratedText, GenerationFailure, GenerationRequest, WritingContext
from paragraph_provenance.generation_config import GenerationConfig, STYLES
from paragraph_provenance.generation_ledger import SPEND_CAP, InvalidLedger
from paragraph_provenance.text import sentence_lengths
from tests.support import ClaudeBatchStub, OpenAIBatchStub


def synthetic_request(model="gpt-6-luna", source="ChatGPT", index=1):
    context_id = f"synthetic:{index}:0"
    return GenerationRequest(
        WritingContext(context_id, "Write about libraries.", ("The library opens late.",)),
        20, source, model, "plain", 0.5, f"{context_id}:{source}",
    )


class BatchGenerationTests(unittest.TestCase):
    def test_ledger_path_must_be_explicit_and_invalid_ledgers_never_create_state(self):
        with patch.dict(os.environ, clear=True):
            with self.assertRaisesRegex(ValueError, "Pass ledger_path"):
                BatchGenerator()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, content in (("missing", None), ("empty", b""), ("corrupt", b"not sqlite")):
                with self.subTest(name=name):
                    path = root / name
                    if content is not None:
                        path.write_bytes(content)
                    with self.assertRaises(InvalidLedger):
                        BatchGenerator(ledger_path=path, clients={})
                    if content is None:
                        self.assertFalse(path.exists())
                    else:
                        self.assertEqual(path.read_bytes(), content)

    def test_deleted_ledger_is_not_recreated_even_by_the_generator_that_initialized_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generation.sqlite3"
            generator = BatchGenerator(ledger_path=path, init_ledger=True, clients={})
            path.unlink()
            with self.assertRaises(InvalidLedger):
                generator.estimate_cost([synthetic_request()])
            self.assertFalse(path.exists())

    def test_openai_batch_records_usage_cost_including_cache_writes_and_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = OpenAIBatchStub()
            generator = BatchGenerator(ledger_path=Path(directory) / "ledger", init_ledger=True,
                                       clients={"ChatGPT": provider})
            request = synthetic_request()
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                outcome = generator.generate([request])[request.request_id]
            self.assertEqual(stdout.getvalue(), "")
            self.assertIn("Generation estimate", stderr.getvalue())
            self.assertIn("ChatGPT batch submitted", stderr.getvalue())
            self.assertIsInstance(outcome, GeneratedText)
            self.assertEqual(outcome.cost_usd, 0.0000131)
            self.assertEqual(provider.sent[0]["body"]["reasoning_effort"], "none")
            self.assertEqual(provider.sent[0]["body"]["temperature"], 0.5)
            self.assertEqual(len(provider.jobs), 1)

    def test_extra_output_tokens_raise_only_the_named_models_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger"
            plain = BatchGenerator(ledger_path=path, init_ledger=True, clients={})
            roomy = BatchGenerator(ledger_path=path, clients={},
                                   extra_output_tokens={"claude-opus-5-5": 4000})
            opus = synthetic_request("claude-opus-5-5", "Claude")
            luna = synthetic_request()
            self.assertEqual(plain.request_fingerprint(opus)["params"]["max_tokens"], 256)
            self.assertEqual(roomy.request_fingerprint(opus)["params"]["max_tokens"], 4256)
            self.assertEqual(roomy.request_fingerprint(luna)["body"]["max_completion_tokens"], 256)
            self.assertEqual(roomy.fingerprint(), plain.fingerprint())

    def test_slow_openai_batch_is_cancelled_and_completed_directly_at_the_standard_price(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(StringIO()):
            provider = OpenAIBatchStub()
            provider.hold, provider.finish_before_cancel, provider.poll_outage = True, 1, True
            path = Path(directory) / "ledger"
            generator = BatchGenerator(ledger_path=path, init_ledger=True, clients={"ChatGPT": provider},
                                       poll_seconds=0, poll_attempts=1)
            requests = [synthetic_request(index=index) for index in (1, 2, 3)]
            with self.assertRaisesRegex(RuntimeError, "Rerun to resume"):
                generator.generate(requests)
            with closing(sqlite3.connect(path)) as db:
                (job_id,) = db.execute("SELECT id FROM jobs").fetchone()

            generator.complete_directly(job_id)
            self.assertEqual(provider.jobs["batch_1"].status, "cancelled")
            self.assertEqual(provider.direct, [line["body"] for line in provider.sent[1:]])
            outcomes = generator.generate(requests)
            self.assertEqual(len(provider.jobs), 1)
            self.assertTrue(all(isinstance(outcomes[request.request_id], GeneratedText) for request in requests))
            # Batch rates for the row the batch finished, twice those rates for the two sent directly.
            self.assertEqual([outcomes[request.request_id].cost_usd for request in requests],
                             [0.0000131, 0.0000262, 0.0000262])

    def test_missing_openai_rows_can_retry_with_known_or_unknown_prior_charge(self):
        for unknown, later_confirmed in ((False, False), (True, False), (True, True)):
            with self.subTest(unknown=unknown, later_confirmed=later_confirmed), tempfile.TemporaryDirectory() as directory:
                provider = OpenAIBatchStub()
                provider.skip_last = True
                provider.unknown_missing_cost = unknown
                path = Path(directory) / "ledger"
                generator = BatchGenerator(ledger_path=path, init_ledger=True, clients={"ChatGPT": provider})
                first, second = synthetic_request(), synthetic_request(index=2)
                outcomes = generator.generate([first, second])
                self.assertIsInstance(outcomes[second.request_id], GenerationFailure)
                self.assertTrue(outcomes[second.request_id].retryable)
                self.assertEqual(outcomes[second.request_id].cost_usd, None if unknown else 0)
                with closing(sqlite3.connect(path)) as db:
                    retained = db.execute(
                        "SELECT charged_or_reserved_usd FROM generation_manifest WHERE request_id = ?",
                        (second.request_id,),
                    ).fetchone()[0]
                self.assertEqual(retained > 0, unknown)
                if later_confirmed:
                    provider.jobs["batch_1"].request_counts.completed = 1
                provider.skip_last = False
                resumed = generator.generate([first, second])
                self.assertEqual(resumed[first.request_id], outcomes[first.request_id])
                self.assertIsInstance(resumed[second.request_id], GeneratedText)
                self.assertEqual(len(provider.sent), 3)
                with closing(sqlite3.connect(path)) as db:
                    historical = db.execute("""
                        SELECT charge FROM attempts WHERE request_id = ? ORDER BY rowid LIMIT 1
                    """, (second.request_id,)).fetchone()[0]
                self.assertEqual(historical > 0, unknown and not later_confirmed)

    def test_seeded_models_styles_temperatures_and_l2_personas(self):
        first, again = GenerationConfig(seed=7), GenerationConfig(seed=7)
        for source in ("Claude", "ChatGPT"):
            requests = [synthetic_request(source=source, index=index) for index in range(100)]
            assigned = [first.assign(request) for request in requests]
            self.assertEqual(assigned, [again.assign(request) for request in requests])
            self.assertEqual({request.prompt_style for request in assigned}, set(STYLES))
            self.assertEqual(
                {request.model for request in assigned},
                set(first.claude_pool if source == "Claude" else first.chatgpt_pool),
            )
            expected = {"provider-default"} if source == "Claude" else {0.3, 0.7, 1.0}
            self.assertEqual({request.temperature for request in assigned}, expected)

        prompts = [first.prompt(replace(synthetic_request(index=i), prompt_style="L2 persona"))
                   for i in range(100)]
        l1s = {prompt.split("first language is ")[1].split(" and who ")[0] for prompt in prompts}
        self.assertEqual(l1s, {
            "Mandarin", "Indonesian", "Japanese", "Korean", "Malay", "Urdu",
            "Filipino", "Thai", "Cantonese",
        })
        beginnings = {
            "plain": "Write the next paragraph",
            "undergrad persona": "Write as an undergraduate",
            "humanize": "Write the next paragraph in natural student prose",
            "expand-notes": "Identify points implied by the context",
            "L2 persona": "Write as a university student whose first language",
        }
        for style in STYLES:
            prompt = first.prompt(replace(synthetic_request(), prompt_style=style))
            self.assertTrue(prompt.startswith(beginnings[style]))
            self.assertIn("Write about libraries.", prompt)
            self.assertIn("The library opens late.", prompt)

    def test_prompt_matches_the_writer_level_and_states_a_hard_word_range(self):
        config = GenerationConfig()
        request = synthetic_request()
        levelled = replace(request, writing_context=replace(request.writing_context, proficiency="basic"))
        prompt = config.prompt(levelled)
        self.assertIn("basic level, with a small everyday vocabulary", prompt)
        self.assertIn("Use short, common words", prompt)
        self.assertIn("Keep reusing the same key words instead of switching to synonyms", prompt)
        self.assertNotIn("commas", prompt)
        self.assertIn("preceding paragraphs, which this student wrote", prompt)
        self.assertIn("Do not add deliberate mistakes.", prompt)
        self.assertNotIn("range of vocabulary", config.prompt(replace(
            request, writing_context=replace(request.writing_context, proficiency="advanced"))))

        opening = replace(request, writing_context=replace(request.writing_context, preceding_paragraphs=()))
        prompt = config.prompt(opening)
        self.assertNotIn("level", prompt)
        self.assertIn("Use short, common words", prompt)
        self.assertNotIn("which this student wrote", prompt)
        self.assertIn("(Start of document.)", prompt)

    def test_word_range_moves_down_by_each_models_measured_overshoot(self):
        config = GenerationConfig()
        ranges = {
            (model, target): config.prompt(replace(synthetic_request(model, source), target_length=target))
            for model, source in (("gpt-6-luna", "ChatGPT"), ("claude-haiku-5-5", "Claude"),
                                  ("claude-opus-5-5", "Claude"))
            for target in (20, 100)
        }
        # gpt-6-luna overshot by 4 words: aim 16 and 96 instead of 20 and 100.
        self.assertIn("in 14 to 18 words, and never more than 18 words", ranges["gpt-6-luna", 20])
        self.assertIn("in 82 to 110 words", ranges["gpt-6-luna", 100])
        # Haiku overshot by 20 words, but never aim below half the target.
        self.assertIn("in 8 to 12 words", ranges["claude-haiku-5-5", 20])
        self.assertIn("in 68 to 92 words", ranges["claude-haiku-5-5", 100])
        # Opus was not measured, so its range stays around the target.
        self.assertIn("in 17 to 23 words", ranges["claude-opus-5-5", 20])

    def test_prompt_copies_the_human_sentence_shape_scaled_to_the_word_range(self):
        config = GenerationConfig()
        request = replace(synthetic_request("claude-opus-5-5", "Claude"), target_length=40)
        shapes = {
            lengths: config.prompt(replace(request, target_sentence_lengths=lengths))
            for lengths in ((), (40,), (5, 20, 15))
        }
        self.assertNotIn("single sentence", shapes[()])
        self.assertNotIn("Use 3 sentences", shapes[()])
        self.assertIn("Write it as a single sentence.", shapes[40,])
        self.assertIn("Use 3 sentences: the shortest about 5 words and the longest about 20 words.",
                      shapes[5, 20, 15])
        # Haiku aims at 20 of 40 words, so the sentence lengths halve with it.
        haiku = config.prompt(replace(request, model="claude-haiku-5-5", target_sentence_lengths=(5, 20, 15)))
        self.assertIn("Use 3 sentences: the shortest about 2 words and the longest about 10 words.", haiku)

    def test_prompt_copies_run_on_sentences_only_when_the_human_paragraph_has_them(self):
        config = GenerationConfig()
        request = replace(synthetic_request("claude-opus-5-5", "Claude"), target_length=80)
        prompts = {
            lengths: config.prompt(replace(request, target_sentence_lengths=lengths))
            for lengths in ((), (12, 30, 18), (8, 31, 20), (35, 9, 42))
        }
        for lengths in ((), (12, 30, 18)):
            self.assertIn("Do not add deliberate mistakes.", prompts[lengths])
            self.assertNotIn("run-on", prompts[lengths])
        self.assertIn("Write your longest sentence the same way", prompts[8, 31, 20])
        self.assertIn("Write your 2 longest sentences the same way", prompts[35, 9, 42])
        for lengths in ((8, 31, 20), (35, 9, 42)):
            self.assertIn("comma splice. Apart from that, do not add deliberate mistakes.", prompts[lengths])
            self.assertNotIn(" Do not add deliberate mistakes.", prompts[lengths])

    def test_build_dataset_freezes_batch_settings_and_actual_costs(self):
        document = KnownHumanDocument(
            "After the storm, volunteers cleared the footpath so children could walk to "
            "school again without crossing the busy main road.",
            dict(corpus="Synthetic", writer_id="1", essay_id="1", prompt_id="1",
                 prompt="Describe a change in your neighbourhood.", discipline=None, genre=None,
                 l1=None, country=None, collection_period="2010", role="train"),
        )
        claude = ClaudeBatchStub(
            text="A new bus station opened near the market, giving residents a quicker way "
                 "to reach shops and services across town.",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generator = BatchGenerator(GenerationConfig(seed=7), ledger_path=root / "ledger", init_ledger=True,
                                       clients={"Claude": claude, "ChatGPT": OpenAIBatchStub()})
            dataset = build_dataset([[document]], generator, DatasetConfig(root / "freeze"))
            self.assertEqual(dataset, FrozenDataset.load(root / "freeze"))
            frozen = json.loads((root / "freeze" / "dataset.json").read_text(encoding="utf-8"))
            config = frozen["generation_config"]
            self.assertEqual(config["seed"], 7)
            self.assertEqual(config["claude_pool"], ["claude-haiku-5-5", "claude-sonnet-5-5"])
            self.assertEqual(config["chatgpt_held_out"], "gpt-6-sol")
            self.assertEqual(config["documentation_checked_date"], "2026-12-03")
            manifest = {entry["source"]: entry for entry in frozen["generation_manifest"]}
            self.assertEqual(manifest["Claude"]["temperature"], "provider-default")
            self.assertGreater(manifest["ChatGPT"]["cost_usd"], 0)
            model = config["models"][manifest["Claude"]["model"]]
            self.assertFalse(model["temperature"])
            self.assertTrue(model["documentation"].startswith("https://"))

            # Best-of-n candidates get one assignment and distinct provider request IDs.
            best = build_dataset([[document]], generator,
                                 DatasetConfig(root / "best-of-3", candidates_per_request=3))
            for source in ("Claude", "ChatGPT"):
                entries = [e for e in best.generation_manifest if e["source"] == source]
                self.assertEqual(sorted(e["candidate"] for e in entries), [0, 1, 2])
                self.assertEqual(len({e["request_id"] for e in entries}), 3)
                self.assertEqual(len({(e["model"], e["prompt_style"], e["temperature"])
                                      for e in entries}), 1)
            with closing(sqlite3.connect(root / "ledger")) as db:
                custom_ids = [json.loads(settings)[1]["custom_id"]
                              for (settings,) in db.execute("SELECT settings FROM attempts")]
            # Candidate 0 is the same request as the single-candidate build, so the ledger reuses it.
            self.assertEqual(len(custom_ids), 6)
            self.assertEqual(len(set(custom_ids)), 6)

    def test_dataset_rebuild_reuses_equivalent_ledger_requests_and_submits_changed_context(self):
        from tests.test_grouped_splits import essay

        document = essay(
            "Synthetic", "1", "1", prompt_text="Write about libraries.",
            text="After the storm, volunteers cleared the footpath so children could walk to "
                 "school again without crossing the busy main road.",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            claude, chatgpt = ClaudeBatchStub(), OpenAIBatchStub()
            generator = BatchGenerator(ledger_path=root / "ledger", init_ledger=True,
                                       clients={"Claude": claude, "ChatGPT": chatgpt})
            legacy = [
                replace(synthetic_request(source=source),
                        writing_context=WritingContext("Synthetic:1:0", "Write about libraries.", ()),
                        target_length=len(document.text.split()),
                        target_sentence_lengths=sentence_lengths(document.text),
                        request_id=f"Synthetic:1:0:{source}")
                for source in ("Claude", "ChatGPT")
            ]
            generator.generate(generator.prepare_requests(legacy))

            first = build_dataset([[document]], generator, DatasetConfig(root / "first"))
            self.assertEqual((len(claude.batches), len(chatgpt.jobs)), (1, 1))
            changed = replace(document, metadata=document.metadata | {"prompt": "Write about parks."})
            second = build_dataset([[changed]], generator, DatasetConfig(root / "second"))
            self.assertEqual((len(claude.batches), len(chatgpt.jobs)), (2, 2))
            third = build_dataset([[changed]], generator, DatasetConfig(root / "third"))
            self.assertEqual((len(claude.batches), len(chatgpt.jobs)), (2, 2))
            original_ids = {entry["request_id"] for entry in first.generation_manifest}
            updated_ids = {entry["request_id"] for entry in second.generation_manifest}
            self.assertTrue(original_ids.isdisjoint(updated_ids))
            self.assertEqual(second, third)
            for request_id in updated_ids:
                self.assertRegex(request_id, r"^Synthetic:1:0:(Claude|ChatGPT):[0-9a-f]{16}$")
            previous = {entry["source"]: entry for entry in second.generation_manifest}
            alternate = next(model for model in generator.config.claude_pool
                             if model != previous["Claude"]["model"])
            new_generator = BatchGenerator(
                replace(generator.config, claude_pool=(alternate,)), ledger_path=root / "ledger",
                clients={"Claude": claude, "ChatGPT": chatgpt},
            )
            fourth = build_dataset([[changed]], new_generator, DatasetConfig(root / "fourth"))
            self.assertEqual((len(claude.batches), len(chatgpt.jobs)), (3, 2))
            current = {entry["source"]: entry for entry in fourth.generation_manifest}
            self.assertNotEqual(current["Claude"]["request_id"], previous["Claude"]["request_id"])
            self.assertEqual(current["ChatGPT"]["request_id"], previous["ChatGPT"]["request_id"])

    def test_held_out_model_is_rejected_before_generating_for_one_train_essay(self):
        from tests.test_grouped_splits import essay

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            claude = ClaudeBatchStub()
            settings = GenerationConfig(claude_pool=("claude-opus-5-5",))
            generator = BatchGenerator(settings, ledger_path=root / "ledger", init_ledger=True,
                                       clients={"Claude": claude, "ChatGPT": OpenAIBatchStub()})
            with self.assertRaisesRegex(ValueError, "Held-out model 'claude-opus-5-5'"):
                build_dataset([[essay("Synthetic", "1", "1")]], generator, DatasetConfig(root / "freeze"))
            self.assertEqual(claude.batches, [])
            self.assertFalse((root / "freeze" / "dataset.json").exists())

    def test_concurrent_provider_reservations_share_the_cap(self):
        polling, release = Event(), Event()

        class WaitingClaude(ClaudeBatchStub):
            def retrieve(self, batch_id):
                polling.set()
                if not release.wait(timeout=10):
                    raise TimeoutError("Test did not release the polling fake")
                return super().retrieve(batch_id)

        with tempfile.TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=1) as pool:
            path = Path(directory) / "ledger"
            config = GenerationConfig()
            model = "claude-sonnet-5-5"
            # Price input so one request reserves about 60% of the cap and a second cannot fit.
            input_bound = len(config.prompt(synthetic_request(model, "Claude", 1)).encode("utf-8")) + 512
            config.models[model] = replace(config.models[model], input_rate=SPEND_CAP * 3 // (5 * input_bound))
            first = BatchGenerator(config, ledger_path=path, init_ledger=True, clients={"Claude": WaitingClaude()})
            second = BatchGenerator(config, ledger_path=path, clients={"Claude": ClaudeBatchStub()})
            future = pool.submit(first.generate, [synthetic_request(model, "Claude", 1)])
            try:
                self.assertTrue(polling.wait(timeout=10))
                with self.assertRaises(SpendCapExceeded):
                    second.generate([synthetic_request(model, "Claude", 2)])
            finally:
                release.set()
            self.assertIsInstance(next(iter(future.result().values())), GeneratedText)
    def test_lost_create_response_can_be_reconciled_without_resubmitting(self):
        context = WritingContext("synthetic:1:0", "Write about libraries.", ())
        request = GenerationRequest(
            context, 20, "Claude", "claude-sonnet-5-5", "plain", 0.5, "synthetic:1:0:Claude",
        )
        provider = ClaudeBatchStub()
        provider.interrupt_create = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generation.sqlite3"
            generator = BatchGenerator(ledger_path=path, clients={"Claude": provider}, init_ledger=True)
            with self.assertRaises(SubmissionUncertain) as error:
                generator.generate([request])
            local_job_id = error.exception.job_id
            resumed = BatchGenerator(ledger_path=path, clients={"Claude": provider})
            with self.assertRaises(SubmissionUncertain):
                resumed.generate([request])
            with self.assertRaisesRegex(ValueError, "Use resume_submission"):
                resumed.abandon_submission(local_job_id)
            resumed.resume_submission(local_job_id, "1")
            returned = resumed.generate([request])
            self.assertAlmostEqual(returned[request.request_id].cost_usd, 0.0002)
            self.assertEqual(len(provider.batches), 1)

    def test_abandon_checks_provider_and_releases_an_absent_submission(self):
        class NoRemoteOnFirstCreate(ClaudeBatchStub):
            def create(self, *, requests):
                if self.interrupt_create:
                    self.interrupt_create = False
                    raise ConnectionError("Synthetic ambiguous create without a remote batch")
                return super().create(requests=requests)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger"
            provider = NoRemoteOnFirstCreate()
            provider.interrupt_create = True
            generator = BatchGenerator(ledger_path=path, init_ledger=True, clients={"Claude": provider})
            request = synthetic_request("claude-sonnet-5-5", "Claude")
            with self.assertRaises(SubmissionUncertain) as raised:
                generator.generate([request])
            generator.abandon_submission(raised.exception.job_id)
            with closing(sqlite3.connect(path)) as db:
                balance = db.execute("SELECT SUM(charged_or_reserved_usd) FROM generation_manifest").fetchone()[0]
            self.assertEqual(balance, 0)
            self.assertIsInstance(generator.generate([request])[request.request_id], GeneratedText)
            self.assertEqual(len(provider.batches), 1)

    def test_openai_reconciliation_validates_metadata_count_and_ids_and_can_correct_unread_job(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger"
            provider = OpenAIBatchStub()
            provider.lose_response = True
            generator = BatchGenerator(ledger_path=path, init_ledger=True, clients={"ChatGPT": provider})
            request = synthetic_request()
            with self.assertRaises(SubmissionUncertain) as raised:
                generator.generate([request])
            local = raised.exception.job_id
            remote = provider.jobs["batch_1"]
            with self.assertRaisesRegex(ValueError, "Use resume_submission"):
                generator.abandon_submission(local)

            remote.metadata = {"generation_job": "different job"}
            with self.assertRaisesRegex(ValueError, "generation_job"):
                generator.resume_submission(local, remote.id)
            remote.metadata = {"generation_job": local}
            remote.request_counts.total = 2
            with self.assertRaisesRegex(ValueError, "request count or IDs"):
                generator.resume_submission(local, remote.id)
            remote.request_counts.total = 1
            original = provider.contents[remote.input_file_id]
            row = json.loads(original)
            provider.contents[remote.input_file_id] = json.dumps({**row, "custom_id": "wrong"})
            with self.assertRaisesRegex(ValueError, "request count or IDs"):
                generator.resume_submission(local, remote.id)
            provider.contents[remote.input_file_id] = original

            # An older release could attach an ID without validating it.
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE jobs SET state = 'submitted', remote_id = 'incorrect' WHERE id = ?", (local,))
            generator.resume_submission(local, remote.id)
            self.assertIsInstance(generator.generate([request])[request.request_id], GeneratedText)
            self.assertEqual(len(provider.jobs), 1)
            with self.assertRaisesRegex(ValueError, "no unread submission"):
                generator.resume_submission(local, remote.id)

    def test_refused_connection_releases_the_reservation_and_is_retryable(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = ClaudeBatchStub()
            provider.refuse_connection = True
            generator = BatchGenerator(ledger_path=Path(directory) / "ledger", init_ledger=True,
                                       clients={"Claude": provider})
            request = synthetic_request("claude-sonnet-5-5", "Claude")
            outcome = generator.generate([request])[request.request_id]
            self.assertIsInstance(outcome, GenerationFailure)
            self.assertTrue(outcome.retryable)
            self.assertEqual(outcome.cost_usd, 0)
            provider.refuse_connection = False
            self.assertIsInstance(generator.generate([request])[request.request_id], GeneratedText)

    def test_charged_truncation_is_final_and_replayed_without_resubmitting(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = ClaudeBatchStub()
            provider.stop_reason = "max_tokens"
            generator = BatchGenerator(ledger_path=Path(directory) / "ledger", init_ledger=True,
                                       clients={"Claude": provider})
            request = synthetic_request("claude-sonnet-5-5", "Claude")
            for _ in range(2):
                outcome = generator.generate([request])[request.request_id]
                self.assertIsInstance(outcome, GenerationFailure)
                self.assertEqual(outcome.reason, "output reached token limit")
                self.assertFalse(outcome.retryable)
                self.assertGreater(outcome.cost_usd, 0)
            self.assertEqual(len(provider.batches), 1)

    def test_cost_from_a_previous_run_counts_against_the_other_provider(self):
        config = GenerationConfig()
        claude, openai = "claude-sonnet-5-5", "gpt-6-luna"
        context = WritingContext("synthetic:1:0", "Write about libraries.", ())
        first = GenerationRequest(context, 20, "Claude", claude, "plain", 0.5, "synthetic:1:0:Claude")
        second = GenerationRequest(context, 20, "ChatGPT", openai, "plain", 0.5, "synthetic:1:0:ChatGPT")
        # Scale the rates to the prompt's input bound, so the test survives prompt changes:
        # each request reserves under US$20 alone, and the first one costs about US$12.
        bound = len(config.prompt(first).encode("utf-8")) + 512
        config.models[claude] = replace(config.models[claude], input_rate=15_000_000_000 // bound)
        config.models[openai] = replace(config.models[openai], input_rate=14_000_000_000 // bound)
        provider = ClaudeBatchStub(input_tokens=bound * 4 // 5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "generation.sqlite3"
            generator = BatchGenerator(config, ledger_path=path, clients={"Claude": provider}, init_ledger=True)
            self.assertAlmostEqual(generator.generate([first])[first.request_id].cost_usd, 12.0, delta=0.01)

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
            generator = BatchGenerator(ledger_path=path, clients={"Claude": provider},
                                       init_ledger=True, poll_seconds=0, poll_attempts=3)
            original = generator.generate([first])
            provider.interrupt_poll = 3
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

    def test_brief_polling_outage_is_retried_without_resubmitting(self):
        context = WritingContext("synthetic:1:0", "Write about libraries.", ())
        request = GenerationRequest(context, 20, "Claude", "claude-sonnet-5-5", "plain", 0.5,
                                    "synthetic:1:0:Claude")
        provider = ClaudeBatchStub()
        provider.interrupt_poll = 2
        with tempfile.TemporaryDirectory() as directory, redirect_stderr(StringIO()):
            generator = BatchGenerator(ledger_path=Path(directory) / "generation.sqlite3",
                                       clients={"Claude": provider}, init_ledger=True,
                                       poll_seconds=0, poll_attempts=3)
            returned = generator.generate([request])
        self.assertEqual(returned[request.request_id].text, "The library lends gardening tools.")
        self.assertEqual(len(provider.batches), 1)

    def test_refuses_over_cap_before_contacting_either_provider(self):
        context = WritingContext("synthetic:1:0", "Write about libraries.", ())
        requests = [
            GenerationRequest(context, 10_000, "Claude", "claude-sonnet-5-5",
                              "plain", 0.5, f"synthetic:{index}:0:Claude")
            for index in range(150)
        ]
        with tempfile.TemporaryDirectory() as directory:
            generator = BatchGenerator(ledger_path=Path(directory) / "generation.sqlite3",
                                       clients={}, init_ledger=True)
            with self.assertRaises(SpendCapExceeded):
                generator.generate(requests)
