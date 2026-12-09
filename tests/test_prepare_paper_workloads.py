"""Tests for ``code/prepare_paper_workloads.py`` (stdlib ``unittest``).

Run with either::

    python3 -m unittest tests.test_prepare_paper_workloads -v
    python3 -m pytest tests/test_prepare_paper_workloads.py -q

No network is used: the loaders are replaced by deterministic fixtures, while
the split, prompt, JSONL and provenance logic runs exactly as in production.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import prepare_paper_workloads as p  # noqa: E402
import roofline_model as rm  # noqa: E402

HAS_ARCHIVE = (ROOT / "results" / rm.PAIRED_ZIP).exists()
requires_archive = unittest.skipUnless(HAS_ARCHIVE, "results/ archive not available")

SCHEMA_KEYS = ["sample_id", "suite", "task", "prompt", "stop", "max_tokens"]


def real_splits() -> dict:
    return json.loads((ROOT / "results" / "v2_paper" / "splits.json").read_text())


def synthetic_nq_validation() -> list:
    """3610 rows; the dev ids carry the archived question text verbatim."""

    rows = [
        {"question": f"unused validation question {index}", "answer": [f"a{index}"]}
        for index in range(p.NQ_POPULATION)
    ]
    if HAS_ARCHIVE:
        selection = p.read_archive_selection(
            ROOT / "results" / rm.PAIRED_ZIP, p.NQ_ARCHIVE_DATASET
        )
        for doc_id, question in selection.items():
            rows[doc_id] = {"question": question, "answer": [f"archived {doc_id}"]}
    return rows


def synthetic_demo_rows(indices) -> list:
    return [
        {"question": f"demo question {index}", "answer": [f"demo answer {index}"]}
        for index in indices
    ]


def synthetic_spec_items() -> list:
    items = []
    question_id = 1
    for index in range(p.SPEC_BENCH_PER_TASK):
        subcategory = p.MT_BENCH_SUBCATEGORIES[index % len(p.MT_BENCH_SUBCATEGORIES)]
        items.append(
            {
                "question_id": question_id,
                "category": subcategory,
                "turns": [
                    f"multi turn question {question_id}?",
                    f"multi turn follow up {question_id}?",
                ],
                "reference": [f"reference answer {question_id}"],
            }
        )
        question_id += 1
    for task in p.SPEC_BENCH_TASKS:
        if task == "mt_bench":
            continue
        for _ in range(p.SPEC_BENCH_PER_TASK):
            items.append(
                {
                    "question_id": question_id,
                    "category": task,
                    "turns": [f"{task} question {question_id}?"],
                    "reference": [f"reference answer {question_id}"],
                }
            )
            question_id += 1
    return items


def nq_meta(**overrides) -> dict:
    meta = {
        "repository": p.NQ_REPOSITORY,
        "revision": p.NQ_REVISION,
        "config": p.NQ_CONFIG,
        "split": p.NQ_VALIDATION_SPLIT,
        "license": p.NQ_LICENSE,
        "rows_source": "fixture",
        "rows": p.NQ_POPULATION,
        "sha256": p.NQ_PARQUET_SHA256["validation"],
        "url": p.NQ_PARQUET_URLS["validation"],
        "bytes": 123,
        "rows_sha256": "0" * 64,
    }
    meta.update(overrides)
    return meta


def spec_meta(**overrides) -> dict:
    meta = {
        "repository": p.SPEC_BENCH_REPOSITORY,
        "commit": p.SPEC_BENCH_COMMIT,
        "path": p.SPEC_BENCH_PATH,
        "url": p.SPEC_BENCH_URL,
        "license": p.SPEC_BENCH_LICENSE,
        "sha256": p.SPEC_BENCH_SHA256,
        "bytes": 456,
        "rows": p.SPEC_BENCH_ROWS,
    }
    meta.update(overrides)
    return meta


# ---------------------------------------------------------------------------
# NQ-Open prompt format
# ---------------------------------------------------------------------------


class NqPromptTest(unittest.TestCase):
    def test_prompt_shape_and_question_mark(self) -> None:
        prompt = p.format_nq_prompt([("who wrote it", "Someone")], "when was it?")
        self.assertEqual(
            prompt,
            "Answer these questions:\n\n"
            "Q: who wrote it?\nA: Someone\n"
            "Q: when was it?\nA:",
        )

    def test_blank_question_rejected(self) -> None:
        with self.assertRaises(p.PrepareError):
            p.format_nq_prompt([("q", "a")], "   ")

    def test_zero_shot_prompt_shape(self) -> None:
        self.assertEqual(
            p.format_nq_prompt([], "when was it?"),
            "Answer these questions:\n\nQ: when was it?\nA:",
        )

    @requires_archive
    def test_matches_archived_prompt_byte_for_byte(self) -> None:
        with zipfile.ZipFile(ROOT / "results" / rm.PAIRED_ZIP) as archive:
            records = json.loads(archive.read("NQ-Open/block0-0-0.json"))
        for record in records[:3]:
            text = record["prompt_text"]
            head, tail = text.rsplit("\nQ: ", 1)
            question = tail[: -len("\nA:")]
            body = "\n" + head[len("Answer these questions:"):].lstrip("\n")
            demos = re.findall(
                r"\nQ: (.*?)\nA: (.*?)(?=\nQ: |\Z)", body, flags=re.S
            )
            self.assertEqual(p.format_nq_prompt(demos, question), text)


# ---------------------------------------------------------------------------
# Frozen NQ-Open split
# ---------------------------------------------------------------------------


class NqSplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits = real_splits()
        cls.entry = cls.splits["datasets"]["nq_open"]
        cls.rows = synthetic_nq_validation()
        cls.canonical = rm.build_splits(ROOT)["datasets"]["nq_open"]

    def test_frozen_ids_verify_against_real_row_count(self) -> None:
        result = p.verify_nq_split(self.entry, self.rows, canonical=self.canonical)
        self.assertEqual(len(result["ids"]["heldout"]), 100)
        self.assertEqual(len(result["ids"]["calibration"]), 100)
        self.assertEqual(len(result["ids"]["dev_only"]), 32)
        for role, role_ids in result["ids"].items():
            self.assertEqual(result["fingerprints"][role], rm.fingerprint(role_ids))

    def test_overlap_is_rejected(self) -> None:
        entry = json.loads(json.dumps(self.entry))
        entry["calibration"]["ids"][0] = entry["heldout"]["ids"][0]
        with self.assertRaises(p.PrepareError):
            p.verify_nq_split(entry, self.rows)

    def test_out_of_range_id_is_rejected(self) -> None:
        entry = json.loads(json.dumps(self.entry))
        entry["heldout"]["ids"][0] = p.NQ_POPULATION
        with self.assertRaises(p.PrepareError):
            p.verify_nq_split(entry, self.rows)

    def test_count_field_must_match_ids(self) -> None:
        entry = json.loads(json.dumps(self.entry))
        entry["heldout"]["count"] = 99
        with self.assertRaises(p.PrepareError):
            p.verify_nq_split(entry, self.rows)

    def test_fingerprint_drift_is_rejected(self) -> None:
        entry = json.loads(json.dumps(self.entry))
        entry["fingerprints"]["heldout"] = "deadbeef"
        with self.assertRaises(p.PrepareError):
            p.verify_nq_split(entry, self.rows)

    def test_canonical_split_mismatch_is_rejected(self) -> None:
        canonical = json.loads(json.dumps(self.canonical))
        canonical["heldout"]["ids"][0] = 0
        with self.assertRaises(p.PrepareError):
            p.verify_nq_split(self.entry, self.rows, canonical=canonical)

    @requires_archive
    def test_archive_row_identity(self) -> None:
        selection = p.read_archive_selection(
            ROOT / "results" / rm.PAIRED_ZIP, p.NQ_ARCHIVE_DATASET
        )
        report = p.verify_archive_row_identity(selection, self.rows)
        self.assertEqual(report["checked"], 32)
        self.assertTrue(report["verified"])

    @requires_archive
    def test_archive_row_identity_detects_a_shifted_row(self) -> None:
        selection = p.read_archive_selection(
            ROOT / "results" / rm.PAIRED_ZIP, p.NQ_ARCHIVE_DATASET
        )
        rows = list(self.rows)
        doc_id = sorted(selection)[0]
        rows[doc_id] = {"question": "some other question", "answer": ["x"]}
        with self.assertRaises(p.PrepareError):
            p.verify_archive_row_identity(selection, rows)


# ---------------------------------------------------------------------------
# NQ-Open demonstrations and samples
# ---------------------------------------------------------------------------


class NqSamplesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits = real_splits()["datasets"]["nq_open"]
        cls.rows = synthetic_nq_validation()
        cls.ids = {
            role: cls.splits[role]["ids"]
            for role in ("dev_only", "calibration", "heldout")
        }
        cls.indices = p.nq_demo_row_indices(p.NQ_TRAIN_ROWS, 5)
        cls.demos = p.build_nq_demonstrations(
            synthetic_demo_rows(cls.indices), cls.indices, cls.rows
        )

    def test_demo_selection_is_frozen(self) -> None:
        self.assertEqual(self.indices, p.nq_demo_row_indices(p.NQ_TRAIN_ROWS, 5))
        self.assertEqual(
            self.indices, [20893, 32353, 36255, 70973, 76447]
        )
        self.assertEqual([demo["train_row"] for demo in self.demos], self.indices)

    def test_zero_shot_picks_no_rows_and_builds_a_prompt(self) -> None:
        self.assertEqual(p.nq_demo_row_indices(p.NQ_TRAIN_ROWS, 0), [])
        samples = p.build_nq_samples(
            self.rows, self.ids, [], roles=("heldout",), limit=1
        )
        self.assertNotIn("\nQ: demo", samples[0]["prompt"])
        self.assertTrue(samples[0]["prompt"].startswith("Answer these questions:\n\nQ: "))

    def test_demo_that_repeats_validation_text_is_rejected(self) -> None:
        rows = synthetic_demo_rows([0, 1])
        leaked = [dict(rows[0]), dict(rows[1])]
        leaked[0]["question"] = self.rows[0]["question"]
        with self.assertRaises(p.PrepareError):
            p.build_nq_demonstrations(leaked, [0, 1], self.rows)

    def test_heldout_samples_schema_and_prompts(self) -> None:
        samples = p.build_nq_samples(self.rows, self.ids, self.demos)
        self.assertEqual(len(samples), 100)
        self.assertEqual(len({sample["sample_id"] for sample in samples}), 100)
        for sample, doc_id in zip(samples, self.ids["heldout"]):
            self.assertEqual(list(sample), SCHEMA_KEYS)
            self.assertEqual(sample["sample_id"], f"nq-open-{doc_id:04d}")
            self.assertEqual(sample["suite"], "nq_open")
            self.assertEqual(sample["task"], "qa")
            self.assertEqual(sample["stop"], list(p.NQ_DEFAULT_STOP))
            self.assertEqual(sample["max_tokens"], p.NQ_DEFAULT_MAX_TOKENS)
            self.assertTrue(sample["prompt"].startswith("Answer these questions:\n\n"))
            self.assertTrue(
                sample["prompt"].endswith(
                    f"Q: {self.rows[doc_id]['question']}?\nA:"
                )
            )

    def test_calibration_and_limit(self) -> None:
        samples = p.build_nq_samples(
            self.rows, self.ids, self.demos, roles=("heldout", "calibration")
        )
        self.assertEqual(len(samples), 200)
        limited = p.build_nq_samples(
            self.rows, self.ids, self.demos, roles=("heldout", "calibration"), limit=7
        )
        self.assertEqual(len(limited), 7)
        with self.assertRaises(p.PrepareError):
            p.build_nq_samples(self.rows, self.ids, self.demos, roles=("nope",))


# ---------------------------------------------------------------------------
# Spec-Bench
# ---------------------------------------------------------------------------


class SpecBenchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.items = synthetic_spec_items()
        cls.summary = p.verify_spec_bench_items(cls.items)
        cls.split = p.split_spec_bench_ids(cls.items)

    def test_release_shape(self) -> None:
        self.assertEqual(len(self.items), 480)
        self.assertEqual(
            self.summary["counts"],
            {task: 80 for task in p.SPEC_BENCH_TASKS},
        )
        self.assertEqual(
            self.summary["subcategories"]["math_reasoning"], 80
        )
        self.assertEqual(sum(
            self.summary["subcategories"][name]
            for name in p.MT_BENCH_SUBCATEGORIES
        ), 80)
        self.assertEqual(self.summary["turn_histogram"], {"1": 400, "2": 80})

    def test_duplicate_question_id_is_rejected(self) -> None:
        items = synthetic_spec_items()
        items[1]["question_id"] = items[0]["question_id"]
        with self.assertRaises(p.PrepareError):
            p.verify_spec_bench_items(items)

    def test_wrong_row_count_is_rejected(self) -> None:
        with self.assertRaises(p.PrepareError):
            p.verify_spec_bench_items(synthetic_spec_items()[:-1])

    def test_unknown_category_is_rejected(self) -> None:
        items = synthetic_spec_items()
        items[0]["category"] = "poetry"
        with self.assertRaises(p.PrepareError):
            p.verify_spec_bench_items(items)

    def test_single_turn_multi_turn_item_is_rejected(self) -> None:
        items = synthetic_spec_items()
        items[0]["turns"] = items[0]["turns"][:1]
        with self.assertRaises(p.PrepareError):
            p.verify_spec_bench_items(items)

    def test_split_is_deterministic_and_covers_the_release(self) -> None:
        again = p.split_spec_bench_ids(synthetic_spec_items())
        self.assertEqual(again, self.split)
        for task in p.SPEC_BENCH_TASKS:
            entry = self.split[task]
            self.assertEqual(len(entry["released"]), 80)
            self.assertEqual(len(entry["calibration"]), 40)
            self.assertEqual(len(entry["heldout"]), 40)
            self.assertFalse(set(entry["calibration"]) & set(entry["heldout"]))
            self.assertEqual(
                sorted(entry["calibration"] + entry["heldout"]),
                entry["released"],
            )

    def test_samples_disclose_only_the_first_turn(self) -> None:
        samples = p.build_spec_bench_samples(self.items)
        self.assertEqual(len(samples), 480)
        self.assertEqual(len({sample["sample_id"] for sample in samples}), 480)
        by_id = {int(str(item["question_id"])): item for item in self.items}
        for sample in samples:
            self.assertEqual(list(sample), SCHEMA_KEYS)
            question_id = int(sample["sample_id"].rsplit("-", 1)[1])
            item = by_id[question_id]
            self.assertEqual(sample["prompt"], str(item["turns"][0]).strip())
            self.assertEqual(sample["stop"], [])
            self.assertEqual(sample["max_tokens"], 1024)
            for later_turn in item["turns"][1:]:
                self.assertNotIn(str(later_turn).strip(), sample["prompt"])
            for reference in item["reference"]:
                self.assertNotIn(str(reference).strip(), sample["prompt"])
        counts = {}
        for sample in samples:
            counts[sample["task"]] = counts.get(sample["task"], 0) + 1
        self.assertEqual(sorted(counts.values()), [80] * 6)

    def test_task_order_and_limit(self) -> None:
        samples = p.build_spec_bench_samples(self.items, limit=5)
        self.assertEqual([sample["task"] for sample in samples], ["mt_bench"] * 5)
        ordered = p.build_spec_bench_samples(self.items)
        self.assertEqual(ordered[0]["task"], "mt_bench")
        self.assertEqual(ordered[-1]["task"], "rag")


# ---------------------------------------------------------------------------
# JSONL, manifest, provenance drift
# ---------------------------------------------------------------------------


class JsonlManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.entry = real_splits()["datasets"]["nq_open"]
        cls.rows = synthetic_nq_validation()
        cls.ids = {
            role: cls.entry[role]["ids"]
            for role in ("dev_only", "calibration", "heldout")
        }
        cls.indices = p.nq_demo_row_indices(p.NQ_TRAIN_ROWS, 5)
        cls.demos = p.build_nq_demonstrations(
            synthetic_demo_rows(cls.indices), cls.indices, cls.rows
        )
        cls.nq = p.build_nq_samples(cls.rows, cls.ids, cls.demos, limit=3)
        cls.spec_items = synthetic_spec_items()
        cls.spec = p.build_spec_bench_samples(cls.spec_items, limit=2)

    def test_jsonl_is_compact_and_newline_terminated(self) -> None:
        text = p.compose_jsonl(self.nq + self.spec)
        self.assertTrue(text.endswith("\n"))
        lines = text.splitlines()
        self.assertEqual(len(lines), 5)
        for line in lines:
            self.assertEqual(list(json.loads(line)), SCHEMA_KEYS)
            self.assertEqual(
                json.dumps(
                    json.loads(line), ensure_ascii=False, separators=(",", ":")
                ),
                line,
            )

    def test_wrong_schema_is_rejected(self) -> None:
        bad = dict(self.nq[0])
        bad["extra"] = 1
        with self.assertRaises(p.PrepareError):
            p.compose_jsonl([bad])

    def test_manifest_maps_samples_to_rows_without_text(self) -> None:
        manifest = p.build_manifest(
            self.nq + self.spec,
            nq_samples=self.nq,
            validation_rows=self.rows,
            split_ids=self.ids,
            demonstrations=self.demos,
            spec_items=self.spec_items,
        )
        self.assertEqual(manifest["jsonl"]["suites"], {"nq_open": 3, "spec_bench": 2})
        nq_row = manifest["nq_open"]["rows"][0]
        self.assertEqual(nq_row["split_role"], "heldout")
        self.assertEqual(nq_row["row_index"], self.ids["heldout"][0])
        self.assertEqual(
            nq_row["demo_train_rows"], [demo["train_row"] for demo in self.demos]
        )
        spec_row = manifest["spec_bench"]["rows"][0]
        self.assertEqual(spec_row["turns_disclosed"], 1)
        self.assertEqual(spec_row["turns_total"], 2)
        payload = json.dumps(manifest)
        for sample in self.nq + self.spec:
            self.assertNotIn(sample["prompt"][:25], payload)


class PaperMeasureCompatibilityTest(unittest.TestCase):
    """The JSONL must be directly consumable by ``code/paper_measure.py``."""

    class _FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [1] * max(1, len(str(text).split()))

    def test_planned_cases_accepts_the_prepared_rows(self) -> None:
        import paper_measure

        entry = real_splits()["datasets"]["nq_open"]
        rows = synthetic_nq_validation()
        ids = {
            role: entry[role]["ids"]
            for role in ("dev_only", "calibration", "heldout")
        }
        indices = p.nq_demo_row_indices(p.NQ_TRAIN_ROWS, 5)
        demos = p.build_nq_demonstrations(
            synthetic_demo_rows(indices), indices, rows
        )
        samples = p.build_nq_samples(rows, ids, demos)
        samples += p.build_spec_bench_samples(synthetic_spec_items())
        cases = paper_measure.planned_cases(
            self._FakeTokenizer(), ["nq_open", "spec_bench", "temp"], samples
        )
        suites = {}
        for case in cases:
            suites[case["suite"]] = suites.get(case["suite"], 0) + 1
        self.assertEqual(suites, {"nq_open": 100, "spec_bench": 480, "temp": 24})
        nq_case = next(case for case in cases if case["suite"] == "nq_open")
        self.assertEqual(nq_case["stops"], list(p.NQ_DEFAULT_STOP))
        self.assertEqual(nq_case["cap"], p.NQ_DEFAULT_MAX_TOKENS)
        self.assertEqual(nq_case["temperature"], 0.0)


class ProvenanceTest(unittest.TestCase):
    def test_identical_pins_are_clean(self) -> None:
        provenance = {
            "splits_file": {"sha256": "a"},
            "nq_open": {
                "revision": p.NQ_REVISION,
                "source": {"sha256": "b", "rows": 3610},
                "ids": {"heldout": [1, 2]},
                "prompt": {"shots": 5},
            },
        }
        self.assertEqual(p.check_frozen_provenance(provenance, provenance), [])

    def test_changed_prompt_fails_closed(self) -> None:
        previous = {"nq_open": {"revision": p.NQ_REVISION, "prompt": {"shots": 5}}}
        current = {"nq_open": {"revision": p.NQ_REVISION, "prompt": {"shots": 3}}}
        with self.assertRaises(p.FrozenInputDrift):
            p.check_frozen_provenance(previous, current)
        diffs = p.check_frozen_provenance(previous, current, accept_new_hashes=True)
        self.assertTrue(any("prompt.shots" in diff for diff in diffs))

    def test_missing_section_fails_closed(self) -> None:
        previous = {"nq_open": {"revision": p.NQ_REVISION}}
        with self.assertRaises(p.FrozenInputDrift):
            p.check_frozen_provenance(previous, {})


# ---------------------------------------------------------------------------
# Rows-API paging identity
# ---------------------------------------------------------------------------


class RowsPagingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [
            {"question": f"question {index}", "answer": [f"answer {index}"]}
            for index in range(p.NQ_POPULATION)
        ]

    def _run(self, pages, rows_source="datasets-server"):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            p, "download_pinned", return_value=(b"", p.NQ_PARQUET_SHA256["validation"])
        ), mock.patch.object(p, "_rows_api_page", side_effect=pages):
            return p.load_nq_validation(
                Path(tmp), rows_source=rows_source, sleep=lambda seconds: None
            )

    def test_pages_assemble_in_row_order(self) -> None:
        def pages(split, offset, length, cache_dir, **kwargs):
            chunk = [
                {"row_idx": index, "row": self.rows[index]}
                for index in range(offset, min(offset + length, p.NQ_POPULATION))
            ]
            return {"num_rows_total": p.NQ_POPULATION, "rows": chunk, "partial": False}

        result = self._run(pages)
        self.assertEqual(result["meta"]["rows_source"], "datasets-server")
        self.assertEqual(result["meta"]["rows"], p.NQ_POPULATION)
        self.assertEqual(result["rows"][-1]["question"], "question 3609")

    def test_shifted_row_index_is_rejected(self) -> None:
        def pages(split, offset, length, cache_dir, **kwargs):
            chunk = [
                {"row_idx": index + 1, "row": self.rows[index]}
                for index in range(offset, min(offset + length, p.NQ_POPULATION))
            ]
            return {"num_rows_total": p.NQ_POPULATION, "rows": chunk, "partial": False}

        with self.assertRaises(p.PrepareError):
            self._run(pages)

    def test_partial_pages_are_rejected(self) -> None:
        def pages(split, offset, length, cache_dir, **kwargs):
            return {
                "num_rows_total": p.NQ_POPULATION,
                "rows": [{"row_idx": 0, "row": self.rows[0]}],
                "partial": True,
            }

        with self.assertRaises(p.PrepareError):
            self._run(pages)


# ---------------------------------------------------------------------------
# End-to-end materialize with fixtures (no network, no GPU)
# ---------------------------------------------------------------------------


class MaterializeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = synthetic_nq_validation()
        self.spec_items = synthetic_spec_items()
        self.splits_path = ROOT / "results" / "v2_paper" / "splits.json"

    def _patches(self, spec_items=None):
        spec_items = spec_items if spec_items is not None else self.spec_items

        def demo_rows(indices, *args, **kwargs):
            return {"rows": synthetic_demo_rows(indices), "meta": {}}

        return (
            mock.patch.object(
                p, "load_nq_validation",
                return_value={"rows": self.rows, "meta": nq_meta()},
            ),
            mock.patch.object(p, "load_nq_demo_rows", side_effect=demo_rows),
            mock.patch.object(
                p, "load_spec_bench_items",
                return_value={"items": spec_items, "meta": spec_meta()},
            ),
        )

    def _materialize(self, out_dir, provenance, **kwargs):
        patches = self._patches(kwargs.pop("spec_items", None))
        with patches[0], patches[1], patches[2]:
            return p.materialize(
                suites=kwargs.pop("suites", ("nq_open", "spec_bench")),
                splits_path=self.splits_path,
                provenance_path=provenance,
                out_dir=out_dir,
                cache_dir=out_dir / "cache",
                sleep=lambda seconds: None,
                **kwargs,
            )

    def test_writes_580_verified_rows_and_a_text_free_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            provenance = Path(tmp) / "provenance.json"
            reports = self._materialize(out_dir, provenance)
            self.assertEqual(reports["jsonl"]["suites"], {"nq_open": 100, "spec_bench": 480})
            rows = [
                json.loads(line)
                for line in (out_dir / "paper_workloads.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(rows), 580)
            self.assertEqual(len({row["sample_id"] for row in rows}), 580)
            sidecar = json.loads(provenance.read_text())
            self.assertEqual(sidecar["nq_open"]["population"], p.NQ_POPULATION)
            self.assertEqual(len(sidecar["nq_open"]["ids"]["heldout"]), 100)
            self.assertEqual(
                len(sidecar["nq_open"]["question_sha256"]["heldout"]), 100
            )
            self.assertEqual(
                sidecar["nq_open"]["demo_source"]["row_indices"],
                [int(demo["train_row"]) for demo in sidecar["nq_open"]["demonstrations"]],
            )
            self.assertEqual(
                sidecar["nq_open"]["demo_source"]["sha256"],
                p.NQ_PARQUET_SHA256["train"],
            )
            self.assertEqual(len(sidecar["spec_bench"]["categories"]), 6)
            self.assertEqual(
                sum(len(entry["prompt_sha256"]) for entry in sidecar["spec_bench"]["categories"].values()),
                480,
            )
            self.assertFalse(sidecar["splits_file"]["rewritten"])
            text = provenance.read_text()
            for sample in rows[:5]:
                self.assertNotIn(sample["prompt"][:30], text)

    def test_rerun_is_byte_stable_and_leaves_the_sidecar_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            provenance = Path(tmp) / "provenance.json"
            self._materialize(out_dir, provenance)
            first_jsonl = (out_dir / "paper_workloads.jsonl").read_bytes()
            first_sidecar = provenance.read_bytes()
            reports = self._materialize(out_dir, provenance)
            self.assertTrue(reports["frozen_check"]["clean"])
            self.assertFalse(reports["frozen_check"]["created"])
            self.assertEqual((out_dir / "paper_workloads.jsonl").read_bytes(), first_jsonl)
            self.assertEqual(provenance.read_bytes(), first_sidecar)

    def test_upstream_drift_fails_closed_then_re_pins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            provenance = Path(tmp) / "provenance.json"
            self._materialize(out_dir, provenance)
            changed = synthetic_spec_items()
            changed[0]["turns"] = ["a rewritten first turn?", "follow up"]
            with self.assertRaises(p.FrozenInputDrift):
                self._materialize(out_dir, provenance, spec_items=changed)
            reports = self._materialize(
                out_dir, provenance, spec_items=changed, accept_new_hashes=True
            )
            self.assertTrue(reports["frozen_check"]["diffs"])
            sidecar = json.loads(provenance.read_text())
            new_sha = p.sha256_text("a rewritten first turn?")
            self.assertEqual(
                sidecar["spec_bench"]["categories"]["mt_bench"]["prompt_sha256"]["1"],
                new_sha,
            )

    def test_nq_only_then_spec_keeps_both_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            provenance = Path(tmp) / "provenance.json"
            self._materialize(out_dir, provenance, suites=("nq_open",))
            self.assertEqual(
                list(json.loads(provenance.read_text())),
                [
                    "schema",
                    "generated_by",
                    "generated_at_utc",
                    "policy",
                    "splits_file",
                    "nq_open",
                ],
            )
            self._materialize(out_dir, provenance, suites=("spec_bench",))
            sidecar = json.loads(provenance.read_text())
            self.assertIn("nq_open", sidecar)
            self.assertIn("spec_bench", sidecar)


if __name__ == "__main__":
    unittest.main(verbosity=2)
