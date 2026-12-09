"""CPU-only, provenance-pinned preparation of the real paper workloads.

This module materialises the *actual* evaluation inputs for the two endpoint
benchmarks without a GPU and without copying benchmark text into the repository:

* **NQ-Open** -- the 100 frozen held-out ids of ``results/v2_paper/splits.json``
  are resolved against the real ``nq_open`` validation split (3610 rows) at a
  pinned Hugging Face revision.  The archived 32 ``dev_only`` ids are re-checked
  row by row against
  ``results/paired-benchmark-data.zip:NQ-Open-stop-control/selection.json`` so
  the id space is proven to be the one every archived run used.
* **Spec-Bench** -- the 480 official questions (six task families, 80 each) from
  ``hemingkx/Spec-Bench`` at a pinned commit.  Only the first turn of the 80
  multi-turn items is disclosed; later turns and every ``reference`` answer stay
  out of the prompt rows.

Why a sidecar instead of more keys in ``splits.json``
-----------------------------------------------------
``tests/test_roofline_model.py`` asserts that ``results/v2_paper/splits.json``
is exactly the output of ``code/roofline_model.py splits``.  The frozen id lists
therefore stay in that file and all new evidence (dataset revision, parquet and
JSONL sha256, per-row question hashes, prompt hashes) is written to
``results/v2_paper/prepare_paper_workloads_provenance.json``.  This script never
regenerates or rewrites ``splits.json``; it verifies it against the live rows.

Redistribution
--------------
``nq_open`` is CC-BY-SA-3.0 and Spec-Bench text is third-party benchmark
content, so prompt text is written **only** to a private JSONL under
``/tmp/specdecode-paper-inputs``.  The committed sidecar contains ids, counts,
revision hashes and sha256 digests - never question, answer or prompt text.

Output schema (one JSON object per line, ready for ``code/paper_measure.py
--inputs``)::

    {"sample_id": "...", "suite": "nq_open" | "spec_bench",
     "task": "...", "prompt": "...", "stop": ["\\n", "\\n\\n"],
     "max_tokens": 32}

Usage
-----
Prepare both suites (network on first run, then cached)::

    python code/prepare_paper_workloads.py

NQ-Open only, forced rows source, machine-readable summary::

    python code/prepare_paper_workloads.py --suites nq_open \
        --rows-source datasets-server --json

Offline re-verification from the cache::

    python code/prepare_paper_workloads.py --offline --json

Re-pin after a reviewed upstream change (the default fails closed)::

    python code/prepare_paper_workloads.py --accept-new-hashes

The committed sidecar is only rewritten when a pin is first recorded, a
reviewed change is accepted, or its policy text changes, so ordinary re-runs
leave git clean.  A later run trusts the sha256 recorded in the sidecar over the
in-code default, which keeps ``--accept-new-hashes`` a one-time action.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import bench_vllm_matrix as bm  # noqa: E402 - stdlib only, no GPU at import time
import roofline_model as rm  # noqa: E402 - split derivation and archive constants

__all__ = [
    "DEFAULT_OUT_DIR",
    "FrozenInputDrift",
    "MT_BENCH_SUBCATEGORIES",
    "NQ_DESCRIPTION",
    "NQ_REPOSITORY",
    "NQ_REVISION",
    "PrepareError",
    "SPEC_BENCH_COMMIT",
    "SPEC_BENCH_REPOSITORY",
    "SPEC_BENCH_SHA256",
    "SPEC_BENCH_TASKS",
    "build_nq_samples",
    "build_nq_demonstrations",
    "build_spec_bench_samples",
    "build_manifest",
    "check_frozen_provenance",
    "compose_jsonl",
    "format_nq_prompt",
    "load_nq_demo_rows",
    "load_nq_validation",
    "load_spec_bench_items",
    "main",
    "materialize",
    "nq_demo_row_indices",
    "spec_bench_task",
    "split_spec_bench_ids",
    "verify_archive_row_identity",
    "verify_nq_split",
    "verify_spec_bench_items",
]

SCHEMA = "prepare-paper-workloads/v1"
DEFAULT_OUT_DIR = Path("/tmp/specdecode-paper-inputs")
USER_AGENT = "spec-decode-bandwidth-bench/prepare-paper-workloads"

# ---------------------------------------------------------------------------
# Pinned upstream inputs (public, immutable revisions)
# ---------------------------------------------------------------------------

#: Hugging Face dataset repository and the immutable commit of card + parquet.
NQ_REPOSITORY = "google-research-datasets/nq_open"
NQ_REVISION = "5dd9790a83002ad084ddeb7c420dc716852c6f28"
NQ_LICENSE = "cc-by-sa-3.0"
NQ_CONFIG = "nq_open"
NQ_VALIDATION_SPLIT = "validation"
NQ_TRAIN_SPLIT = "train"
NQ_POPULATION = 3610
NQ_TRAIN_ROWS = 87925
NQ_PARQUET_URLS: Dict[str, str] = {
    "validation": (
        f"https://huggingface.co/api/datasets/{NQ_REPOSITORY}"
        "/parquet/nq_open/validation/0.parquet"
    ),
    "train": (
        f"https://huggingface.co/api/datasets/{NQ_REPOSITORY}"
        "/parquet/nq_open/train/0.parquet"
    ),
}
#: sha256 of the converted parquet files on ``refs/convert/parquet``; recorded so
#: a regenerated parquet file cannot silently change the rows.
NQ_PARQUET_SHA256: Dict[str, str] = {
    "validation": "b074bed0bccb56fa1551a8ac1c9c51ce89bc11c7fbb6a9c713b2c33a98531e12",
    "train": "25d3a544324f900b31ebc05a3a5686bdd5b9b42738133500675c3f20eee7d83a",
}
NQ_ROWS_API = "https://datasets-server.huggingface.co/rows"
NQ_ROWS_PAGE = 100
#: The archive selection file whose plain-text questions prove the id space.
NQ_ARCHIVE_DATASET = "NQ-Open-stop-control"

#: ``hemingkx/Spec-Bench`` holds the official 480-question release.
SPEC_BENCH_REPOSITORY = "https://github.com/hemingkx/Spec-Bench"
SPEC_BENCH_COMMIT = "66230f10cb0a02aced5ef3ce1e85163c16160454"
SPEC_BENCH_PATH = "data/spec_bench/question.jsonl"
SPEC_BENCH_URL = (
    f"{SPEC_BENCH_REPOSITORY}/raw/{SPEC_BENCH_COMMIT}/{SPEC_BENCH_PATH}"
)
SPEC_BENCH_SHA256 = "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04"
SPEC_BENCH_LICENSE = "Apache-2.0"
SPEC_BENCH_ROWS = 480
SPEC_BENCH_PER_TASK = 80
SPEC_BENCH_CALIBRATION = 40
SPEC_BENCH_HELDOUT = 40
SPEC_BENCH_TASKS: Tuple[str, ...] = (
    "mt_bench",
    "translation",
    "summarization",
    "qa",
    "math_reasoning",
    "rag",
)
#: The eight MT-Bench subcategories that Spec-Bench reports as ``mt_bench``.
MT_BENCH_SUBCATEGORIES: Tuple[str, ...] = (
    "writing",
    "roleplay",
    "reasoning",
    "math",
    "coding",
    "extraction",
    "stem",
    "humanities",
)
_SPEC_BENCH_SINGLE_TURN = (
    "translation",
    "summarization",
    "qa",
    "math_reasoning",
    "rag",
)

#: lm-eval ``nq_open`` reproduction (verified against all 192 archived prompts).
NQ_DESCRIPTION = "Answer these questions:\n\n"
NQ_DEFAULT_SHOTS = 5
NQ_DEFAULT_MAX_TOKENS = 32
#: ``bench_vllm_matrix.NQ_OPEN_STOP_STRINGS``: honest short-answer Goodput.
NQ_DEFAULT_STOP: Tuple[str, ...] = tuple(bm.NQ_OPEN_STOP_STRINGS)
SPEC_BENCH_DEFAULT_MAX_TOKENS = 1024  # official evaluation default

DEFAULT_SPLITS = REPO_ROOT / "results" / "v2_paper" / "splits.json"
DEFAULT_PROVENANCE = (
    REPO_ROOT / "results" / "v2_paper" / "prepare_paper_workloads_provenance.json"
)


class PrepareError(RuntimeError):
    """A pinned input, a frozen split or a dataset invariant did not hold."""


class FrozenInputDrift(PrepareError):
    """The freshly loaded data disagrees with the committed provenance sidecar."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _row_text_sha256(text: Any) -> str:
    """Identity digest of one dataset cell; edge whitespace is ignored."""

    return sha256_text(str(text).strip())


def _normalize_question(text: Any) -> str:
    """Case/punctuation-insensitive key used only for leakage checks."""

    return " ".join(str(text).strip().rstrip("?").strip().lower().split())


def _first_answer(row: Mapping[str, Any]) -> str:
    answers = row.get("answer")
    if isinstance(answers, str):
        answers = [answers]
    if not answers:
        raise PrepareError(
            f"NQ-Open row has no answer: {str(row.get('question'))[:40]!r}"
        )
    answer = str(answers[0]).strip()
    if not answer:
        raise PrepareError("NQ-Open row has a blank first answer")
    return answer


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_atomic(path: Path, data: Any) -> None:
    """Write text or bytes atomically, creating parent directories."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if isinstance(data, bytes):
        tmp.write_bytes(data)
    else:
        tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Cached public downloads (stdlib HTTP, retries on throttling)
# ---------------------------------------------------------------------------


def http_get(
    url: str,
    cache_path: Path,
    *,
    offline: bool = False,
    retries: int = 6,
    timeout: float = 90.0,
    sleep=time.sleep,
) -> bytes:
    """Return the bytes of ``url``, caching them at ``cache_path``."""

    cache_path = Path(cache_path)
    if cache_path.exists():
        return cache_path.read_bytes()
    if offline:
        raise PrepareError(f"--offline but {cache_path} is not cached")
    delay = 1.0
    last: Optional[str] = None
    for attempt in range(1, retries + 1):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read()
            write_atomic(cache_path, data)
            return data
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code} for {url}"
            retryable = exc.code in (408, 425, 429, 500, 502, 503, 504)
            if not retryable or attempt == retries:
                break
            sleep(delay)
            delay = min(delay * 2.0, 30.0)
        except urllib.error.URLError as exc:  # pragma: no cover - network only
            last = f"{exc.reason} for {url}"
            if attempt == retries:
                break
            sleep(delay)
            delay = min(delay * 2.0, 30.0)
    raise PrepareError(f"download failed ({last})")


def download_pinned(
    url: str,
    cache_path: Path,
    expected_sha256: str,
    *,
    accept_new_hashes: bool = False,
    offline: bool = False,
) -> Tuple[bytes, str]:
    """Download (or reuse) a pinned file and compare its digest."""

    data = http_get(url, cache_path, offline=offline)
    digest = sha256_bytes(data)
    if digest != expected_sha256 and not accept_new_hashes:
        raise PrepareError(
            f"{url} sha256={digest} != pinned {expected_sha256}; "
            "review the upstream change and re-run with --accept-new-hashes"
        )
    return data, digest


# ---------------------------------------------------------------------------
# NQ-Open loaders
# ---------------------------------------------------------------------------


def _rows_api_page(
    split: str,
    offset: int,
    length: int,
    cache_dir: Path,
    *,
    offline: bool,
    sleep,
) -> Mapping[str, Any]:
    query = (
        f"dataset={urllib.parse.quote(NQ_REPOSITORY, safe='')}"
        f"&config={NQ_CONFIG}&split={split}"
        f"&offset={int(offset)}&length={int(length)}&revision={NQ_REVISION}"
    )
    cache_path = Path(cache_dir) / f"rows-{split}-{int(offset):06d}-{int(length)}.json"
    raw = http_get(f"{NQ_ROWS_API}?{query}", cache_path, offline=offline, sleep=sleep)
    payload = json.loads(raw)
    if payload.get("partial"):
        raise PrepareError(f"datasets-server returned partial rows for {split}@{offset}")
    return payload


def _read_parquet_rows(path: Path) -> Optional[List[Mapping[str, Any]]]:
    try:  # optional: GPU envs have pyarrow, the CPU-only CI may not
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        return None
    return [dict(row) for row in pq.read_table(str(path)).to_pylist()]


def _validate_nq_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise PrepareError("NQ-Open returned no rows")
    for index, row in enumerate(rows):
        if not str(row.get("question") or "").strip():
            raise PrepareError(f"NQ-Open row {index} has no question")
        _first_answer(row)


def load_nq_validation(
    cache_dir: Path = DEFAULT_OUT_DIR / "cache",
    *,
    rows_source: str = "auto",
    offline: bool = False,
    accept_new_hashes: bool = False,
    expected_sha256: Optional[str] = None,
    sleep=time.sleep,
) -> Dict[str, Any]:
    """Load the real NQ-Open validation rows plus provenance metadata.

    ``rows_source`` is ``auto`` (parquet when pyarrow is importable, otherwise
    the datasets-server JSON API), ``parquet`` or ``datasets-server``.  Both
    paths return the official row order.
    """

    if rows_source not in ("auto", "parquet", "datasets-server"):
        raise PrepareError(f"unknown rows source: {rows_source}")
    cache_dir = Path(cache_dir)
    parquet_path = cache_dir / "nq_open-validation.parquet"
    parquet_bytes, parquet_sha = download_pinned(
        NQ_PARQUET_URLS["validation"],
        parquet_path,
        expected_sha256 or NQ_PARQUET_SHA256["validation"],
        accept_new_hashes=accept_new_hashes,
        offline=offline,
    )

    rows = None
    if rows_source != "datasets-server":
        rows = _read_parquet_rows(parquet_path)
    source = "parquet"
    if rows is None:
        if rows_source == "parquet":
            raise PrepareError(
                "--rows-source parquet needs pyarrow (pip install pyarrow)"
            )
        rows = []
        total: Optional[int] = None
        while total is None or len(rows) < total:
            payload = _rows_api_page(
                NQ_VALIDATION_SPLIT,
                len(rows),
                NQ_ROWS_PAGE,
                cache_dir,
                offline=offline,
                sleep=sleep,
            )
            total = int(payload["num_rows_total"])
            chunk = payload.get("rows") or []
            if not chunk:
                raise PrepareError(f"empty rows page at offset {len(rows)}")
            for item in chunk:
                if int(item["row_idx"]) != len(rows):
                    raise PrepareError(
                        f"row identity mismatch: expected {len(rows)}, "
                        f"got {item['row_idx']}"
                    )
                rows.append(item["row"])
            if len(rows) < total:
                sleep(0.35)  # datasets-server throttles unthrottled clients (429)
        source = "datasets-server"

    _validate_nq_rows(rows)
    if len(rows) != NQ_POPULATION:
        raise PrepareError(
            f"nq_open validation has {len(rows)} rows, expected {NQ_POPULATION}"
        )
    meta = {
        "repository": NQ_REPOSITORY,
        "revision": NQ_REVISION,
        "config": NQ_CONFIG,
        "split": NQ_VALIDATION_SPLIT,
        "license": NQ_LICENSE,
        "rows_source": source,
        "rows": len(rows),
        "sha256": parquet_sha,
        "url": NQ_PARQUET_URLS["validation"],
        "bytes": len(parquet_bytes),
        "rows_sha256": sha256_text(
            json.dumps(
                [[row["question"], list(row["answer"])] for row in rows],
                ensure_ascii=False,
                separators=(",", ":"),
            )
        ),
    }
    return {"rows": rows, "meta": meta}


def load_nq_demo_rows(
    row_indices: Sequence[int],
    cache_dir: Path = DEFAULT_OUT_DIR / "cache",
    *,
    rows_source: str = "auto",
    offline: bool = False,
    accept_new_hashes: bool = False,
    expected_sha256: Optional[str] = None,
    sleep=time.sleep,
) -> Dict[str, Any]:
    """Fetch exactly the sampled NQ-Open *train* rows used as demonstrations.

    The train parquet is downloaded and hashed for provenance.  When pyarrow is
    unavailable only the sampled offsets are fetched from the datasets-server,
    so no client ever pulls all 87,925 train rows.
    """

    row_indices = [int(index) for index in row_indices]
    if not row_indices:
        return {"rows": [], "meta": {"row_indices": []}}
    cache_dir = Path(cache_dir)
    if any(not 0 <= index < NQ_TRAIN_ROWS for index in row_indices):
        raise PrepareError(f"train row index outside 0..{NQ_TRAIN_ROWS - 1}")

    rows = None
    source = "parquet"
    train_path = cache_dir / "nq_open-train.parquet"
    _, train_sha = download_pinned(
        NQ_PARQUET_URLS["train"],
        train_path,
        expected_sha256 or NQ_PARQUET_SHA256["train"],
        accept_new_hashes=accept_new_hashes,
        offline=offline,
    )
    if rows_source != "datasets-server":
        table = _read_parquet_rows(train_path)
        if table is not None:
            rows = [table[index] for index in row_indices]
    if rows is None:
        if rows_source == "parquet":
            raise PrepareError(
                "--rows-source parquet needs pyarrow (pip install pyarrow)"
            )
        rows = []
        for index in row_indices:
            payload = _rows_api_page(
                NQ_TRAIN_SPLIT, index, 1, cache_dir, offline=offline, sleep=sleep
            )
            chunk = payload.get("rows") or []
            if len(chunk) != 1 or int(chunk[0]["row_idx"]) != index:
                raise PrepareError(
                    f"datasets-server train row identity mismatch at {index}"
                )
            rows.append(chunk[0]["row"])
        source = "datasets-server"
    _validate_nq_rows(rows)
    for index, row in zip(row_indices, rows):
        if not str(row.get("question") or "").strip():
            raise PrepareError(f"NQ-Open train row {index} has no question")
    meta = {
        "repository": NQ_REPOSITORY,
        "revision": NQ_REVISION,
        "split": NQ_TRAIN_SPLIT,
        "license": NQ_LICENSE,
        "rows_source": source,
        "sha256": train_sha,
        "url": NQ_PARQUET_URLS["train"],
        "row_indices": row_indices,
    }
    return {"rows": rows, "meta": meta}


# ---------------------------------------------------------------------------
# NQ-Open: prompt format, demonstrations, frozen split verification
# ---------------------------------------------------------------------------


def format_nq_prompt(
    demonstrations: Sequence[Tuple[str, str]], question: str
) -> str:
    """Reproduce lm-eval's ``nq_open`` prompt (verified against the archive).

    Shape::

        Answer these questions:

        Q: <demo question>?
        A: <demo answer>
        ...
        Q: <held-out question>?
        A:

    All 192 archived NQ-Open prompts rebuild byte-for-byte from this function.
    """

    core = str(question).strip()
    if core.endswith("?"):
        core = core[:-1].rstrip()
    if not core:
        raise PrepareError("NQ-Open prompt needs a non-empty question")
    parts = []
    for demo_question, demo_answer in demonstrations:
        demo_core = str(demo_question).strip()
        if demo_core.endswith("?"):
            demo_core = demo_core[:-1].rstrip()
        parts.append(f"Q: {demo_core}?\nA: {str(demo_answer).strip()}")
    if not parts:
        return NQ_DESCRIPTION + f"Q: {core}?\nA:"
    return NQ_DESCRIPTION + "\n".join(parts) + f"\nQ: {core}?\nA:"


def nq_demo_row_indices(
    train_rows: int = NQ_TRAIN_ROWS,
    shots: int = NQ_DEFAULT_SHOTS,
    seed: Optional[int] = None,
) -> List[int]:
    """Deterministically pick demonstration row indices in the train split."""

    if shots < 0:
        raise PrepareError("--nq-shots cannot be negative")
    if shots == 0:
        return []
    if shots > int(train_rows):
        raise PrepareError(f"cannot draw {shots} demos from {train_rows} train rows")
    if seed is None:
        seed = rm.derive_seed("demos", f"nq_open:{int(shots)}shot")
    order = list(range(int(train_rows)))
    random.Random(int(seed)).shuffle(order)
    return sorted(order[: int(shots)])


def build_nq_demonstrations(
    demo_rows: Sequence[Mapping[str, Any]],
    row_indices: Sequence[int],
    validation_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Validate and package demonstrations that never touch validation rows."""

    if len(demo_rows) != len(row_indices):
        raise PrepareError("demonstration rows and indices disagree")
    excluded = {_normalize_question(row.get("question")) for row in validation_rows}
    demonstrations: List[Dict[str, Any]] = []
    for index, row in zip(row_indices, demo_rows):
        question = str(row.get("question") or "").strip()
        key = _normalize_question(question)
        if not key:
            raise PrepareError(f"demonstration row {index} has no question")
        if key in excluded:
            raise PrepareError(
                f"demonstration train row {index} repeats a validation question; "
                "pick another --nq-demo-seed"
            )
        demonstrations.append(
            {"train_row": int(index), "question": question, "answer": _first_answer(row)}
        )
    return demonstrations


def verify_nq_split(
    split_entry: Mapping[str, Any],
    validation_rows: Sequence[Mapping[str, Any]],
    *,
    canonical: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Check the frozen ids against the real rows, the counts and the policy."""

    population = len(validation_rows)
    if population != int(rm.DATASETS["nq_open"]["population"]):
        raise PrepareError(
            f"nq_open population is {population}, splits.json assumes "
            f"{rm.DATASETS['nq_open']['population']}"
        )
    roles = ("dev_only", "calibration", "heldout")
    ids: Dict[str, List[int]] = {}
    for role in roles:
        entry = split_entry.get(role)
        if not isinstance(entry, Mapping):
            raise PrepareError(f"nq_open split entry is missing {role}")
        role_ids = [int(value) for value in entry.get("ids") or ()]
        if int(entry.get("count", -1)) != len(role_ids):
            raise PrepareError(f"nq_open {role} count field disagrees with its ids")
        if len(set(role_ids)) != len(role_ids):
            raise PrepareError(f"nq_open {role} has duplicate ids")
        if any(not 0 <= value < population for value in role_ids):
            raise PrepareError(f"nq_open {role} contains an out-of-range id")
        ids[role] = role_ids
    expected = {
        "calibration": int(rm.DATASETS["nq_open"]["calibration"]),
        "heldout": int(rm.DATASETS["nq_open"]["heldout"]),
    }
    if len(ids["calibration"]) != expected["calibration"]:
        raise PrepareError("nq_open calibration count differs from the split policy")
    if len(ids["heldout"]) != expected["heldout"]:
        raise PrepareError("nq_open heldout count differs from the split policy")
    overlap = (
        set(ids["dev_only"]) & set(ids["calibration"])
        | set(ids["dev_only"]) & set(ids["heldout"])
        | set(ids["calibration"]) & set(ids["heldout"])
    )
    if overlap:
        raise PrepareError(f"nq_open split leakage: {sorted(overlap)[:10]}")
    fingerprints = {role: rm.fingerprint(role_ids) for role, role_ids in ids.items()}
    recorded = split_entry.get("fingerprints") or {}
    for role, fingerprint in fingerprints.items():
        if role in recorded and recorded[role] != fingerprint:
            raise PrepareError(f"nq_open {role} fingerprint mismatch")
        questions = [
            _normalize_question(validation_rows[index].get("question"))
            for index in ids[role]
        ]
        if len(set(questions)) != len(questions):
            raise PrepareError(f"nq_open {role} resolves to duplicate question text")
    if canonical is not None:
        reference = {
            role: [int(value) for value in canonical[role].get("ids") or ()]
            for role in roles
        }
        if {role: ids[role] for role in roles} != reference:
            raise PrepareError(
                "results/v2_paper/splits.json disagrees with "
                "code/roofline_model.py; run `python code/roofline_model.py splits`"
            )
    return {"ids": ids, "fingerprints": fingerprints}


def read_archive_selection(zip_path: Path, dataset: str) -> Dict[int, str]:
    """The archived ``selection.json`` maps ``doc_id`` -> question text."""

    try:
        with zipfile.ZipFile(str(zip_path)) as archive:
            raw = archive.read(f"{dataset}/selection.json")
    except (OSError, KeyError) as exc:
        raise PrepareError(
            f"cannot read {zip_path}:{dataset}/selection.json"
        ) from exc
    return {int(key): str(value) for key, value in json.loads(raw).items()}


def verify_archive_row_identity(
    selection: Mapping[int, str],
    validation_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Prove the archived dev ids point at the same live validation rows."""

    mismatches = []
    for doc_id, question in sorted(selection.items()):
        if not 0 <= int(doc_id) < len(validation_rows):
            mismatches.append({"doc_id": int(doc_id), "reason": "out of range"})
            continue
        live = str(validation_rows[int(doc_id)].get("question") or "").strip()
        if live != question.strip():
            mismatches.append(
                {
                    "doc_id": int(doc_id),
                    "archived_sha256": _row_text_sha256(question),
                    "live_sha256": _row_text_sha256(live),
                }
            )
    if mismatches:
        raise PrepareError(f"NQ-Open archive row identity mismatch: {mismatches[:3]}")
    return {
        "checked": len(selection),
        "source": f"results/{rm.PAIRED_ZIP}:{NQ_ARCHIVE_DATASET}/selection.json",
        "mismatches": 0,
        "verified": True,
    }


def build_nq_samples(
    validation_rows: Sequence[Mapping[str, Any]],
    split_ids: Mapping[str, Sequence[int]],
    demonstrations: Sequence[Mapping[str, Any]],
    *,
    roles: Sequence[str] = ("heldout",),
    stop: Sequence[str] = NQ_DEFAULT_STOP,
    max_tokens: int = NQ_DEFAULT_MAX_TOKENS,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Build the private JSONL rows for the requested NQ-Open roles."""

    if int(max_tokens) < 1:
        raise PrepareError("NQ-Open max_tokens must be positive")
    demo_pairs = [(demo["question"], demo["answer"]) for demo in demonstrations]
    samples: List[Dict[str, Any]] = []
    for role in roles:
        if role not in split_ids:
            raise PrepareError(f"unknown NQ-Open role: {role}")
        for doc_id in split_ids[role]:
            row = validation_rows[int(doc_id)]
            prompt = format_nq_prompt(demo_pairs, str(row["question"]))
            samples.append(
                {
                    "sample_id": f"nq-open-{int(doc_id):04d}",
                    "suite": "nq_open",
                    "task": "qa",
                    "prompt": prompt,
                    "stop": [str(value) for value in stop],
                    "max_tokens": int(max_tokens),
                }
            )
            if limit is not None and len(samples) >= int(limit):
                return samples
    return samples


# ---------------------------------------------------------------------------
# Spec-Bench: official loader, six task families, first turn only
# ---------------------------------------------------------------------------


def load_spec_bench_items(
    cache_dir: Path = DEFAULT_OUT_DIR / "cache",
    *,
    offline: bool = False,
    accept_new_hashes: bool = False,
    expected_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Load the official 480-question release from the pinned commit."""

    data, digest = download_pinned(
        SPEC_BENCH_URL,
        Path(cache_dir) / "spec_bench-question.jsonl",
        expected_sha256 or SPEC_BENCH_SHA256,
        accept_new_hashes=accept_new_hashes,
        offline=offline,
    )
    items: List[Dict[str, Any]] = []
    for number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise PrepareError(
                f"Spec-Bench line {number} is not JSON: {exc}"
            ) from exc
    meta = {
        "repository": SPEC_BENCH_REPOSITORY,
        "commit": SPEC_BENCH_COMMIT,
        "path": SPEC_BENCH_PATH,
        "url": SPEC_BENCH_URL,
        "license": SPEC_BENCH_LICENSE,
        "sha256": digest,
        "bytes": len(data),
        "rows": len(items),
    }
    return {"items": items, "meta": meta}


def spec_bench_task(category: Any) -> str:
    value = str(category or "").strip()
    if value in MT_BENCH_SUBCATEGORIES:
        return "mt_bench"
    if value in _SPEC_BENCH_SINGLE_TURN:
        return value
    raise PrepareError(f"unknown Spec-Bench category: {value!r}")


def verify_spec_bench_items(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Validate the official 480-item release and its six task families."""

    if len(items) != SPEC_BENCH_ROWS:
        raise PrepareError(
            f"Spec-Bench has {len(items)} rows, expected {SPEC_BENCH_ROWS}"
        )
    seen: Dict[int, str] = {}
    counts: Dict[str, int] = {task: 0 for task in SPEC_BENCH_TASKS}
    subcategories: Dict[str, int] = {}
    turn_histogram: Dict[str, int] = {}
    for index, item in enumerate(items):
        try:
            question_id = int(str(item.get("question_id")))
        except (TypeError, ValueError) as exc:
            raise PrepareError(
                f"Spec-Bench row {index} has a bad question_id"
            ) from exc
        if question_id in seen:
            raise PrepareError(f"duplicate Spec-Bench question_id {question_id}")
        task = spec_bench_task(item.get("category"))
        turns = item.get("turns")
        if not isinstance(turns, list) or not turns:
            raise PrepareError(f"Spec-Bench {question_id} has no turns")
        if not str(turns[0]).strip():
            raise PrepareError(f"Spec-Bench {question_id} has a blank first turn")
        if task == "mt_bench" and len(turns) < 2:
            raise PrepareError(
                f"Spec-Bench {question_id} is multi-turn but has {len(turns)} turn(s)"
            )
        seen[question_id] = task
        counts[task] += 1
        subcategories[str(item.get("category"))] = (
            subcategories.get(str(item.get("category")), 0) + 1
        )
        turn_histogram[str(len(turns))] = turn_histogram.get(str(len(turns)), 0) + 1
    bad = {task: count for task, count in counts.items() if count != SPEC_BENCH_PER_TASK}
    if bad:
        raise PrepareError(f"Spec-Bench task coverage is wrong: {bad}")
    for task in _SPEC_BENCH_SINGLE_TURN:
        if subcategories.get(task) != SPEC_BENCH_PER_TASK:
            raise PrepareError(f"Spec-Bench {task} raw category has the wrong count")
    return {
        "counts": counts,
        "subcategories": dict(sorted(subcategories.items())),
        "turn_histogram": dict(sorted(turn_histogram.items())),
        "question_ids": seen,
    }


def split_spec_bench_ids(
    items: Sequence[Mapping[str, Any]],
    *,
    per_task: int = SPEC_BENCH_PER_TASK,
    calibration: int = SPEC_BENCH_CALIBRATION,
) -> Dict[str, Dict[str, List[int]]]:
    """Apply the documented per-task 40/40 rule to the released id list."""

    if not 0 < int(calibration) < int(per_task):
        raise PrepareError("Spec-Bench calibration share must be inside (0, per_task)")
    by_task: Dict[str, List[int]] = {task: [] for task in SPEC_BENCH_TASKS}
    for item in items:
        by_task[spec_bench_task(item.get("category"))].append(
            int(str(item["question_id"]))
        )
    output: Dict[str, Dict[str, List[int]]] = {}
    for task in SPEC_BENCH_TASKS:
        ids = sorted(by_task[task])
        if len(ids) != per_task or len(set(ids)) != len(ids):
            raise PrepareError(
                f"Spec-Bench {task} released ids are not {per_task} unique items"
            )
        seed = rm.derive_seed("calibration", f"spec_bench:{task}")
        shuffled = list(ids)
        random.Random(seed).shuffle(shuffled)
        calibration_ids = sorted(shuffled[:calibration])
        heldout_ids = sorted(shuffled[calibration:])
        if set(calibration_ids) & set(heldout_ids):
            raise PrepareError(f"Spec-Bench {task} calibration/heldout overlap")
        if sorted(calibration_ids + heldout_ids) != ids:
            raise PrepareError(f"Spec-Bench {task} split misses released ids")
        output[task] = {
            "released": ids,
            "calibration": calibration_ids,
            "heldout": heldout_ids,
        }
    return output


def build_spec_bench_samples(
    items: Sequence[Mapping[str, Any]],
    *,
    max_tokens: int = SPEC_BENCH_DEFAULT_MAX_TOKENS,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """One prompt per official item; only the first turn is disclosed."""

    if int(max_tokens) < 1:
        raise PrepareError("Spec-Bench max_tokens must be positive")
    ordered = sorted(
        items,
        key=lambda item: (
            SPEC_BENCH_TASKS.index(spec_bench_task(item.get("category"))),
            int(str(item["question_id"])),
        ),
    )
    samples: List[Dict[str, Any]] = []
    for item in ordered:
        samples.append(
            {
                "sample_id": f"spec-bench-{int(str(item['question_id']))}",
                "suite": "spec_bench",
                "task": spec_bench_task(item.get("category")),
                "prompt": str(item["turns"][0]).strip(),
                "stop": [],
                "max_tokens": int(max_tokens),
            }
        )
        if limit is not None and len(samples) >= int(limit):
            return samples
    return samples


# ---------------------------------------------------------------------------
# Private JSONL + text-free manifest
# ---------------------------------------------------------------------------


def compose_jsonl(samples: Sequence[Mapping[str, Any]]) -> str:
    """One compact JSON object per line with exactly the six agreed keys."""

    lines = []
    keys = ["sample_id", "suite", "task", "prompt", "stop", "max_tokens"]
    for sample in samples:
        if list(sample) != keys:
            raise PrepareError(f"unexpected sample schema: {sorted(sample)}")
        lines.append(
            json.dumps(
                sample, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
        )
    return "\n".join(lines) + "\n"


def build_manifest(
    samples: Sequence[Mapping[str, Any]],
    *,
    nq_samples: Sequence[Mapping[str, Any]] = (),
    validation_rows: Sequence[Mapping[str, Any]] = (),
    split_ids: Optional[Mapping[str, Sequence[int]]] = None,
    demonstrations: Sequence[Mapping[str, Any]] = (),
    spec_items: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Per-sample ids, roles and digests (no benchmark text)."""

    role_of: Dict[int, str] = {}
    for role, ids in (split_ids or {}).items():
        for doc_id in ids:
            role_of[int(doc_id)] = role
    nq_manifest = []
    for sample in nq_samples:
        doc_id = int(sample["sample_id"].rsplit("-", 1)[1])
        nq_manifest.append(
            {
                "sample_id": sample["sample_id"],
                "row_index": doc_id,
                "split_role": role_of.get(doc_id, "unknown"),
                "question_sha256": _row_text_sha256(
                    validation_rows[doc_id]["question"]
                ),
                "prompt_sha256": sha256_text(sample["prompt"]),
                "demo_train_rows": [int(demo["train_row"]) for demo in demonstrations],
            }
        )
    spec_manifest = []
    if spec_items is not None:
        by_id = {int(str(item["question_id"])): item for item in spec_items}
        for sample in samples:
            if sample["suite"] != "spec_bench":
                continue
            question_id = int(sample["sample_id"].rsplit("-", 1)[1])
            item = by_id[question_id]
            spec_manifest.append(
                {
                    "sample_id": sample["sample_id"],
                    "question_id": question_id,
                    "category": str(item.get("category")),
                    "turns_disclosed": 1,
                    "turns_total": len(item.get("turns") or ()),
                    "prompt_sha256": sha256_text(sample["prompt"]),
                }
            )
    return {
        "schema": SCHEMA + "/manifest",
        "jsonl": {
            "rows": len(samples),
            "sha256": sha256_text(compose_jsonl(samples)),
            "suites": {
                suite: sum(1 for sample in samples if sample["suite"] == suite)
                for suite in ("nq_open", "spec_bench")
            },
        },
        "nq_open": {"rows": nq_manifest},
        "spec_bench": {"rows": spec_manifest},
    }


# ---------------------------------------------------------------------------
# Committed provenance sidecar (ids and digests only)
# ---------------------------------------------------------------------------


def nq_provenance(
    *,
    meta: Mapping[str, Any],
    split: Mapping[str, Any],
    validation_rows: Sequence[Mapping[str, Any]],
    demonstrations: Sequence[Mapping[str, Any]],
    samples: Sequence[Mapping[str, Any]],
    prompt: Mapping[str, Any],
    archive_identity: Mapping[str, Any],
    demo_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    roles = ("dev_only", "calibration", "heldout")
    question_sha256 = {
        role: {
            str(int(doc_id)): _row_text_sha256(validation_rows[int(doc_id)]["question"])
            for doc_id in split["ids"][role]
        }
        for role in roles
    }
    return {
        "repository": meta["repository"],
        "revision": meta["revision"],
        "config": meta["config"],
        "split": meta["split"],
        "license": meta["license"],
        "source": {
            "url": meta["url"],
            "sha256": meta["sha256"],
            "bytes": meta["bytes"],
            "rows": meta["rows"],
            "rows_sha256": meta["rows_sha256"],
            "rows_source": meta["rows_source"],
        },
        "population": meta["rows"],
        "split_fingerprints": dict(split["fingerprints"]),
        "ids": {role: [int(value) for value in split["ids"][role]] for role in roles},
        "question_sha256": question_sha256,
        "archive_row_identity": dict(archive_identity),
        "prompt": dict(prompt),
        "demo_source": {
            "repository": NQ_REPOSITORY,
            "revision": NQ_REVISION,
            "split": NQ_TRAIN_SPLIT,
            "url": (demo_meta or {}).get("url", NQ_PARQUET_URLS["train"]),
            "sha256": (demo_meta or {}).get(
                "sha256", NQ_PARQUET_SHA256["train"]
            ),
            "rows": NQ_TRAIN_ROWS,
            "row_indices": [int(demo["train_row"]) for demo in demonstrations],
        },
        "demonstrations": [
            {
                "train_row": int(demo["train_row"]),
                "question_sha256": _row_text_sha256(demo["question"]),
                "answer_sha256": _row_text_sha256(demo["answer"]),
            }
            for demo in demonstrations
        ],
        "sample_prompt_sha256": {
            sample["sample_id"]: sha256_text(sample["prompt"]) for sample in samples
        },
        "samples": {
            "rows": len(samples),
            "sha256": sha256_text(compose_jsonl(samples)),
        },
    }


def spec_bench_provenance(
    *,
    meta: Mapping[str, Any],
    summary: Mapping[str, Any],
    task_split: Mapping[str, Mapping[str, Sequence[int]]],
    samples: Sequence[Mapping[str, Any]],
    prompt: Mapping[str, Any],
) -> Dict[str, Any]:
    prompt_sha256: Dict[str, Dict[str, str]] = {task: {} for task in SPEC_BENCH_TASKS}
    for sample in samples:
        if sample["suite"] != "spec_bench":
            continue
        question_id = int(sample["sample_id"].rsplit("-", 1)[1])
        prompt_sha256[sample["task"]][str(question_id)] = sha256_text(sample["prompt"])
    categories = {
        task: {
            "released": [int(value) for value in task_split[task]["released"]],
            "calibration": [int(value) for value in task_split[task]["calibration"]],
            "heldout": [int(value) for value in task_split[task]["heldout"]],
            "prompt_sha256": dict(sorted(prompt_sha256[task].items(), key=lambda kv: int(kv[0]))),
        }
        for task in SPEC_BENCH_TASKS
    }
    return {
        "repository": meta["repository"],
        "commit": meta["commit"],
        "path": meta["path"],
        "license": meta["license"],
        "source": {
            "url": meta["url"],
            "sha256": meta["sha256"],
            "bytes": meta["bytes"],
            "rows": meta["rows"],
        },
        "task_order": list(SPEC_BENCH_TASKS),
        "multi_turn_subcategories": list(MT_BENCH_SUBCATEGORIES),
        "counts": {task: int(summary["counts"][task]) for task in SPEC_BENCH_TASKS},
        "subcategory_counts": dict(summary["subcategories"]),
        "turn_histogram": dict(summary["turn_histogram"]),
        "categories": categories,
        "prompt": dict(prompt),
        "samples": {
            "rows": sum(1 for sample in samples if sample["suite"] == "spec_bench"),
            "sha256": sha256_text(
                compose_jsonl([s for s in samples if s["suite"] == "spec_bench"])
            ),
        },
    }


def _stable_projection(provenance: Mapping[str, Any]) -> str:
    """Sidecar content minus timestamps and source-transport details."""

    clone = json.loads(json.dumps(provenance))
    clone.pop("generated_at_utc", None)
    for section, keys in (("nq_open", ("rows_source", "bytes")), ("spec_bench", ("bytes",))):
        source = (clone.get(section) or {}).get("source")
        if isinstance(source, dict):
            for key in keys:
                source.pop(key, None)
    return json.dumps(clone, sort_keys=True)


def _frozen_view(provenance: Mapping[str, Any]) -> Dict[str, Any]:
    """The deterministic part of the sidecar: no timestamps, no byte counts."""

    view: Dict[str, Any] = {
        "splits_file_sha256": (provenance.get("splits_file") or {}).get("sha256")
    }
    nq = provenance.get("nq_open")
    if isinstance(nq, Mapping):
        view["nq_open"] = {
            "revision": nq.get("revision"),
            "source_sha256": (nq.get("source") or {}).get("sha256"),
            "source_rows": (nq.get("source") or {}).get("rows"),
            "ids": nq.get("ids"),
            "split_fingerprints": nq.get("split_fingerprints"),
            "question_sha256": nq.get("question_sha256"),
            "demonstrations": nq.get("demonstrations"),
            "prompt": nq.get("prompt"),
            "archive_row_identity": nq.get("archive_row_identity"),
            "sample_prompt_sha256": nq.get("sample_prompt_sha256"),
        }
        if "demo_source" in nq:
            view["nq_open"]["demo_source"] = {
                "sha256": (nq.get("demo_source") or {}).get("sha256"),
                "row_indices": (nq.get("demo_source") or {}).get("row_indices"),
            }
    spec = provenance.get("spec_bench")
    if isinstance(spec, Mapping):
        view["spec_bench"] = {
            "commit": spec.get("commit"),
            "source_sha256": (spec.get("source") or {}).get("sha256"),
            "source_rows": (spec.get("source") or {}).get("rows"),
            "task_order": spec.get("task_order"),
            "counts": spec.get("counts"),
            "prompt": spec.get("prompt"),
            "categories": spec.get("categories"),
        }
    return view


def _diff_paths(left: Any, right: Any, prefix: str = "") -> List[str]:
    """Diff a pinned sidecar against a fresh one.

    Keys only present in the *fresh* sidecar are schema additions and are
    allowed; a pinned key that changed or disappeared fails closed.
    """

    if isinstance(left, Mapping) and isinstance(right, Mapping):
        diffs: List[str] = []
        for key in sorted(left):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in right:
                diffs.append(f"{path}: missing from the fresh sidecar")
                continue
            diffs.extend(_diff_paths(left[key], right[key], path))
        return diffs
    if isinstance(left, list) and isinstance(right, list):
        if left == right:
            return []
        return [f"{prefix}: {len(left)} vs {len(right)} entries differ"]
    if left != right:
        return [f"{prefix}: {left!r} != {right!r}"]
    return []


def check_frozen_provenance(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
    *,
    accept_new_hashes: bool = False,
) -> List[str]:
    """Fail closed when fresh inputs differ from the committed pins."""

    before = _frozen_view(previous)
    after = _frozen_view(current)
    diffs: List[str] = []
    for section, value in before.items():
        if section not in after:
            diffs.append(f"{section}: present in the sidecar but not re-prepared")
        else:
            diffs.extend(_diff_paths(value, after[section], section))
    if diffs and not accept_new_hashes:
        raise FrozenInputDrift(
            "prepared inputs drifted from the committed provenance sidecar; "
            "review the upstream change and re-run with --accept-new-hashes:\n  "
            + "\n  ".join(diffs[:12])
        )
    return diffs


# ---------------------------------------------------------------------------
# Orchestration and CLI
# ---------------------------------------------------------------------------


def _nq_prompt_config(
    shots: int,
    demo_seed: int,
    stop: Sequence[str],
    max_tokens: int,
    roles: Sequence[str],
) -> Dict[str, Any]:
    return {
        "description": NQ_DESCRIPTION.rstrip("\n"),
        "demo_line": "Q: <question>?\\nA: <answer>",
        "demo_delimiter": "\\n",
        "final_line": "Q: <question>?\\nA:",
        "shots": int(shots),
        "demo_seed": int(demo_seed),
        "demo_pool": f"{NQ_REPOSITORY}@{NQ_REVISION}:{NQ_TRAIN_SPLIT}",
        "stop": [str(value) for value in stop],
        "max_tokens": int(max_tokens),
        "roles": [str(role) for role in roles],
        "archive_prompt_fidelity": (
            "all 192 archived NQ-Open prompts rebuild byte-for-byte from "
            "format_nq_prompt(); only the sampled demonstrations differ"
        ),
    }


def _spec_bench_prompt_config(max_tokens: int) -> Dict[str, Any]:
    return {
        "chat_template_applied": False,
        "turns_disclosed": 1,
        "first_turn_only": True,
        "reference_fields_used": False,
        "stop": [],
        "max_tokens": int(max_tokens),
    }


def materialize(
    *,
    suites: Sequence[str],
    splits_path: Path = DEFAULT_SPLITS,
    provenance_path: Path = DEFAULT_PROVENANCE,
    out_dir: Path = DEFAULT_OUT_DIR,
    cache_dir: Optional[Path] = None,
    rows_source: str = "auto",
    offline: bool = False,
    accept_new_hashes: bool = False,
    nq_shots: int = NQ_DEFAULT_SHOTS,
    nq_demo_seed: Optional[int] = None,
    nq_stop: Sequence[str] = NQ_DEFAULT_STOP,
    nq_max_tokens: int = NQ_DEFAULT_MAX_TOKENS,
    nq_roles: Sequence[str] = ("heldout",),
    spec_bench_max_tokens: int = SPEC_BENCH_DEFAULT_MAX_TOKENS,
    limit: Optional[int] = None,
    sleep=time.sleep,
) -> Dict[str, Any]:
    """Load, verify and write the private JSONL plus the committed sidecar."""

    splits_path = Path(splits_path)
    provenance_path = Path(provenance_path)
    out_dir = Path(out_dir)
    cache_dir = Path(cache_dir) if cache_dir is not None else out_dir / "cache"
    requested = list(dict.fromkeys(suites))
    unknown = [suite for suite in requested if suite not in ("nq_open", "spec_bench")]
    if unknown:
        raise PrepareError(f"unknown suite(s): {unknown}")
    if not requested:
        raise PrepareError("at least one suite must be requested")
    roles = [str(role) for role in nq_roles]
    for role in roles:
        if role not in ("heldout", "calibration"):
            raise PrepareError(f"unknown NQ-Open role: {role}")

    splits_sha = sha256_bytes(splits_path.read_bytes())
    splits = _read_json(splits_path)
    datasets = splits.get("datasets") or {}
    canonical = rm.build_splits(REPO_ROOT)["datasets"]["nq_open"]
    if datasets.get("nq_open") != canonical:
        raise PrepareError(
            "results/v2_paper/splits.json nq_open block disagrees with "
            "code/roofline_model.py; run `python code/roofline_model.py splits`"
        )

    previous: Mapping[str, Any] = {}
    if provenance_path.exists():
        previous = _read_json(provenance_path)
    previous_nq = previous.get("nq_open") or {}
    previous_spec = previous.get("spec_bench") or {}
    nq_pin = (previous_nq.get("source") or {}).get("sha256")
    demo_pin = (previous_nq.get("demo_source") or {}).get("sha256")
    spec_pin = (previous_spec.get("source") or {}).get("sha256")
    provenance: Dict[str, Any] = {
        "schema": SCHEMA,
        "generated_by": "code/prepare_paper_workloads.py",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": {
            "redistribution": (
                "benchmark text stays in a private JSONL under /tmp; this file "
                "only records ids, counts and sha256 digests"
            ),
            "nq_open_license": NQ_LICENSE,
            "spec_bench_license": SPEC_BENCH_LICENSE,
            "third_party_text": (
                "Spec-Bench aggregates upstream benchmark suites; their own "
                "terms apply to the prompt text, which is never committed"
            ),
            "splits_file": "results/v2_paper/splits.json (frozen, not rewritten)",
        },
        "splits_file": {
            "path": "results/v2_paper/splits.json",
            "sha256": splits_sha,
            "rewritten": False,
        },
    }
    for section in ("nq_open", "spec_bench"):
        if section not in requested and isinstance(previous.get(section), Mapping):
            provenance[section] = previous[section]

    reports: Dict[str, Any] = {"suites": requested, "splits": {}}
    nq_samples: List[Dict[str, Any]] = []
    spec_samples: List[Dict[str, Any]] = []
    validation_rows: Sequence[Mapping[str, Any]] = ()
    demonstrations: List[Dict[str, Any]] = []
    split_ids: Optional[Dict[str, List[int]]] = None
    spec_items: Optional[Sequence[Mapping[str, Any]]] = None

    if "nq_open" in requested:
        loaded = load_nq_validation(
            cache_dir,
            rows_source=rows_source,
            offline=offline,
            accept_new_hashes=accept_new_hashes,
            expected_sha256=nq_pin,
            sleep=sleep,
        )
        validation_rows = loaded["rows"]
        split = verify_nq_split(datasets["nq_open"], validation_rows, canonical=canonical)
        split_ids = split["ids"]
        archive_identity = verify_archive_row_identity(
            read_archive_selection(
                REPO_ROOT / "results" / rm.PAIRED_ZIP, NQ_ARCHIVE_DATASET
            ),
            validation_rows,
        )
        demo_seed = (
            int(nq_demo_seed)
            if nq_demo_seed is not None
            else rm.derive_seed("demos", f"nq_open:{int(nq_shots)}shot")
        )
        demo_indices = nq_demo_row_indices(NQ_TRAIN_ROWS, int(nq_shots), demo_seed)
        demo_loaded = load_nq_demo_rows(
            demo_indices,
            cache_dir,
            rows_source=rows_source,
            offline=offline,
            accept_new_hashes=accept_new_hashes,
            expected_sha256=demo_pin,
            sleep=sleep,
        )
        demo_rows = demo_loaded["rows"]
        demonstrations = build_nq_demonstrations(
            demo_rows, demo_indices, validation_rows
        )
        nq_samples = build_nq_samples(
            validation_rows,
            split_ids,
            demonstrations,
            roles=tuple(roles),
            stop=tuple(nq_stop),
            max_tokens=int(nq_max_tokens),
            limit=limit,
        )
        provenance["nq_open"] = nq_provenance(
            meta=loaded["meta"],
            split=split,
            validation_rows=validation_rows,
            demonstrations=demonstrations,
            samples=nq_samples,
            prompt=_nq_prompt_config(
                int(nq_shots), demo_seed, tuple(nq_stop), int(nq_max_tokens), roles
            ),
            archive_identity=archive_identity,
            demo_meta=demo_loaded["meta"],
        )
        reports["splits"]["nq_open"] = {
            "population": len(validation_rows),
            "dev_only_ids": len(split_ids["dev_only"]),
            "calibration_ids": len(split_ids["calibration"]),
            "heldout_ids": len(split_ids["heldout"]),
            "archive_row_identity_checked": archive_identity["checked"],
            "rows_source": loaded["meta"]["rows_source"],
            "sha256": loaded["meta"]["sha256"],
            "samples": len(nq_samples),
            "roles": roles,
            "demo_train_rows": [int(demo["train_row"]) for demo in demonstrations],
            "demo_seed": demo_seed,
        }

    if "spec_bench" in requested:
        loaded_spec = load_spec_bench_items(
            cache_dir,
            offline=offline,
            accept_new_hashes=accept_new_hashes,
            expected_sha256=spec_pin,
        )
        spec_items = loaded_spec["items"]
        summary = verify_spec_bench_items(spec_items)
        task_split = split_spec_bench_ids(spec_items)
        spec_samples = build_spec_bench_samples(
            spec_items, max_tokens=int(spec_bench_max_tokens), limit=limit
        )
        provenance["spec_bench"] = spec_bench_provenance(
            meta=loaded_spec["meta"],
            summary=summary,
            task_split=task_split,
            samples=spec_samples,
            prompt=_spec_bench_prompt_config(int(spec_bench_max_tokens)),
        )
        reports["splits"]["spec_bench"] = {
            "rows": len(spec_items),
            "counts": summary["counts"],
            "subcategory_counts": summary["subcategories"],
            "turn_histogram": summary["turn_histogram"],
            "sha256": loaded_spec["meta"]["sha256"],
            "samples": len(spec_samples),
        }

    ordered = nq_samples + spec_samples
    jsonl = compose_jsonl(ordered)
    manifest = build_manifest(
        ordered,
        nq_samples=nq_samples,
        validation_rows=validation_rows,
        split_ids=split_ids,
        demonstrations=demonstrations,
        spec_items=spec_items,
    )

    diffs: List[str] = []
    if previous:
        diffs = check_frozen_provenance(
            previous, provenance, accept_new_hashes=accept_new_hashes
        )
    reports["frozen_check"] = {
        "clean": not diffs,
        "created": not bool(previous),
        "diffs": diffs[:12],
    }

    jsonl_path = out_dir / "paper_workloads.jsonl"
    manifest_path = out_dir / "paper_workloads_manifest.json"
    summary_path = out_dir / "paper_workloads_summary.json"
    # Keep committed reruns byte-stable: only touch the sidecar when a pin is
    # newly recorded, a reviewed change was accepted, or its prose changed.
    write_atomic(jsonl_path, jsonl)
    write_atomic(manifest_path, json.dumps(manifest, indent=2) + "\n")
    if (
        not previous
        or diffs
        or _stable_projection(previous) != _stable_projection(provenance)
    ):
        write_atomic(provenance_path, json.dumps(provenance, indent=2) + "\n")
    reports["outputs"] = {
        "jsonl": str(jsonl_path),
        "manifest": str(manifest_path),
        "provenance": str(provenance_path),
        "summary": str(summary_path),
    }
    reports["jsonl"] = {
        "rows": len(ordered),
        "bytes": len(jsonl.encode("utf-8")),
        "sha256": sha256_text(jsonl),
        "suites": manifest["jsonl"]["suites"],
    }
    write_atomic(summary_path, json.dumps(reports, indent=2, sort_keys=True) + "\n")
    return reports


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare provenance-pinned NQ-Open / Spec-Bench workloads (CPU only)."
        )
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=("nq_open", "spec_bench"),
        default=["nq_open", "spec_bench"],
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--provenance", type=Path, default=DEFAULT_PROVENANCE)
    parser.add_argument("--nq-shots", type=int, default=NQ_DEFAULT_SHOTS)
    parser.add_argument("--nq-demo-seed", type=int, default=None)
    parser.add_argument(
        "--nq-stop",
        nargs="+",
        default=list(NQ_DEFAULT_STOP),
        help="stop strings passed to the engine (default: newline variants)",
    )
    parser.add_argument("--nq-max-tokens", type=int, default=NQ_DEFAULT_MAX_TOKENS)
    parser.add_argument(
        "--nq-roles",
        nargs="+",
        choices=("heldout", "calibration"),
        default=["heldout"],
    )
    parser.add_argument(
        "--spec-bench-max-tokens", type=int, default=SPEC_BENCH_DEFAULT_MAX_TOKENS
    )
    parser.add_argument(
        "--rows-source", choices=("auto", "parquet", "datasets-server"), default="auto"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="debug only: cap samples per suite (paper_measure expects all rows)",
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--accept-new-hashes",
        action="store_true",
        help="re-pin a reviewed upstream change instead of failing closed",
    )
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        reports = materialize(
            suites=tuple(args.suites),
            splits_path=args.splits,
            provenance_path=args.provenance,
            out_dir=args.out_dir,
            cache_dir=args.cache_dir,
            rows_source=args.rows_source,
            offline=args.offline,
            accept_new_hashes=args.accept_new_hashes,
            nq_shots=args.nq_shots,
            nq_demo_seed=args.nq_demo_seed,
            nq_stop=args.nq_stop,
            nq_max_tokens=args.nq_max_tokens,
            nq_roles=args.nq_roles,
            spec_bench_max_tokens=args.spec_bench_max_tokens,
            limit=args.limit,
        )
    except PrepareError as exc:
        print(f"prepare_paper_workloads: FAILED: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(reports, indent=2, sort_keys=True))
    else:
        for suite, details in reports.get("splits", {}).items():
            print(f"[{suite}] {json.dumps(details, sort_keys=True)}")
        print(f"[jsonl] {json.dumps(reports['jsonl'], sort_keys=True)}")
        print(f"[frozen] {json.dumps(reports['frozen_check'], sort_keys=True)}")
        print(f"[out] {reports['outputs']['jsonl']}")
        print(f"[out] {reports['outputs']['provenance']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
