"""
No-network tests for the ``util`` apps.

The LLM is never actually called: :meth:`LLMRouterClient.translate` and
:meth:`LLMRouterClient.extended_conversation_with_model` (plus the
:meth:`LLMRouterClient.version` probe) are monkeypatched with deterministic
fake responses, so the whole pipeline (loading, threading, buffering, flushing
and on-disk output) is exercised offline.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest import mock

import pytest

from llm_router_lib.client import LLMRouterClient

from llm_router_cli.util.retry import with_retries
from llm_router_cli.util.translate import TranslateApp
from llm_router_cli.util.genai_classifier import GenAIClassifierApp
from llm_router_cli.util.genai_data_augmentation import GenAIDataAugmentationApp


# --------------------------------------------------------------------- #
# Fake LLM responses / patches
# --------------------------------------------------------------------- #
class _FakeTranslateItem:
    def __init__(self, original: str, translated: str):
        self.original = original
        self.translated = translated


class _FakeTranslateResponse:
    def __init__(self, items):
        self.response = items


def _fake_translate(self, model=None, texts=None, **kwargs):  # noqa: ANN001
    return _FakeTranslateResponse(
        [_FakeTranslateItem(t, f"TR:{t}") for t in (texts or [])]
    )


class _FakeConvResponse:
    def __init__(self, text: str):
        self.response = text


class _FakeVersionResponse:
    version = "9.9.9-test"


@pytest.fixture
def fake_translate(monkeypatch):
    monkeypatch.setattr(LLMRouterClient, "translate", _fake_translate)
    return _fake_translate


def _install_fake_extended(monkeypatch, payload_json: str):
    """Install a fake ``extended_conversation_with_model`` returning *payload_json*."""

    def _fake_extended(
        self,
        user_last_statement=None,
        system_prompt=None,
        model=None,
        temperature=None,
        **kwargs,
    ):  # noqa: ANN001
        return _FakeConvResponse(payload_json)

    monkeypatch.setattr(
        LLMRouterClient, "extended_conversation_with_model", _fake_extended
    )
    return _fake_extended


@pytest.fixture
def fake_conversation(monkeypatch):
    return _install_fake_extended(
        monkeypatch, '{"exists": true, "class": "feature1", "confidence": 0.9}'
    )


@pytest.fixture
def fake_augmentation(monkeypatch):
    return _install_fake_extended(
        monkeypatch, '{"augmented_examples": ["ex-1", "ex-2"], "note": "ok"}'
    )


@pytest.fixture
def fake_version(monkeypatch):
    monkeypatch.setattr(
        LLMRouterClient, "version", lambda self, **kw: _FakeVersionResponse()
    )
    return lambda self, **kw: _FakeVersionResponse()


def _write_jsonl(path: Path, records) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path):
    records = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# --------------------------------------------------------------------- #
# translate
# --------------------------------------------------------------------- #
def _translate_kwargs(dataset_paths, accept_field=None, output=None):
    return dict(
        dataset_paths=list(dataset_paths),
        model_name="test-model",
        llm_router_url="http://localhost:8080",
        llm_router_token=None,
        llm_router_timeout=10,
        dataset_type=None,
        accept_fields=list(accept_field or []),
        num_workers=1,
        batch_size=8,
        output=output,
    )


def test_translate_writes_translated_jsonl_next_to_input(tmp_path, fake_translate):
    data_file = tmp_path / "data.jsonl"
    _write_jsonl(data_file, [{"text": "hello", "title": "world"}])
    before = data_file.read_text(encoding="utf-8")

    app = TranslateApp(
        **_translate_kwargs([data_file], accept_field=["text", "title"])
    )
    app.run()
    app.close()

    out_file = tmp_path / "data.translated.jsonl"
    assert out_file.is_file(), "expected data.translated.jsonl next to input"
    records = _read_jsonl(out_file)
    assert records == [{"text": "TR:hello", "title": "TR:world"}]

    # The input file must be left untouched.
    assert data_file.read_text(encoding="utf-8") == before


def test_translate_single_output_file(tmp_path, fake_translate):
    f1 = tmp_path / "a.jsonl"
    f2 = tmp_path / "b.jsonl"
    _write_jsonl(f1, [{"text": "one"}])
    _write_jsonl(f2, [{"text": "two"}, {"text": "three"}])

    out_file = tmp_path / "merged" / "all.jsonl"
    app = TranslateApp(
        **_translate_kwargs([f1, f2], accept_field=["text"], output=str(out_file))
    )
    app.run()
    app.close()

    records = _read_jsonl(out_file)
    assert records == [{"text": "TR:one"}, {"text": "TR:two"}, {"text": "TR:three"}]
    # No per-input files should be created when -o is used.
    assert not (tmp_path / "a.translated.jsonl").exists()
    assert not (tmp_path / "b.translated.jsonl").exists()


def test_translate_accept_field_filters(tmp_path, fake_translate):
    data_file = tmp_path / "data.jsonl"
    _write_jsonl(data_file, [{"text": "hello", "keep": "x", "drop": "y"}])

    app = TranslateApp(**_translate_kwargs([data_file], accept_field=["text"]))
    app.run()
    app.close()

    records = _read_jsonl(tmp_path / "data.translated.jsonl")
    assert records == [{"text": "TR:hello"}]
    # Only the accepted field is present in the output record.
    assert set(records[0].keys()) == {"text"}


def test_translate_no_accept_field_translates_all_string_fields(
    tmp_path, fake_translate
):
    data_file = tmp_path / "data.jsonl"
    _write_jsonl(data_file, [{"text": "hello", "title": "world", "n": 42}])

    app = TranslateApp(**_translate_kwargs([data_file]))  # no accept_field
    app.run()
    app.close()

    records = _read_jsonl(tmp_path / "data.translated.jsonl")
    # both string fields are translated; non-string values pass through
    assert records == [{"text": "TR:hello", "title": "TR:world", "n": 42}]


def test_translate_empty_file_no_error(tmp_path, fake_translate):
    data_file = tmp_path / "empty.jsonl"
    data_file.write_text("", encoding="utf-8")

    app = TranslateApp(**_translate_kwargs([data_file], accept_field=["text"]))
    app.run()  # must not raise
    app.close()

    out_file = tmp_path / "empty.translated.jsonl"
    assert out_file.is_file()
    assert not _read_jsonl(out_file)


# --------------------------------------------------------------------- #
# genai-classifier
# --------------------------------------------------------------------- #
def test_classifier_writes_jsonl_no_xlsx(tmp_path, fake_conversation, fake_version):
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    _write_jsonl(
        dataset_dir / "data.jsonl",
        [{"Tekst": "t1"}, {"Tekst": "t2"}, {"Tekst": "t3"}],
    )

    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "feature1.prompt").write_text(
        "Classify the text. Respond with JSON.", encoding="utf-8"
    )

    output_dir = tmp_path / "out"
    output_dir.mkdir()

    app = GenAIClassifierApp(
        dataset_dir=dataset_dir,
        prompts_dir=prompts_dir,
        llm_router_url="http://localhost:8080",
        model_name="gpt-oss:120b",
        temperature=0.0,
        batch_save_size=5,
        dry_run=False,
        output_dir=output_dir,
        verbose=False,
        num_workers=2,
        n_sample=None,  # process all
        dataset_paths=[],
        text_column_name="Tekst",
    )
    app.run()

    main_out = output_dir / "data.jsonl"
    clean_out = output_dir / "data_clean_labels.jsonl"
    assert main_out.is_file()
    assert clean_out.is_file()

    records = _read_jsonl(main_out)
    assert len(records) == 3
    for rec in records:
        assert rec["field"] == "Tekst"
        assert rec["text"] in {"t1", "t2", "t3"}
        feats = {f["name"]: f["response"] for f in rec["features"]}
        assert feats["feature1"]["exists"] is True

    clean = _read_jsonl(clean_out)
    assert len(clean) == 3
    assert all(rec["labels"] == ["feature1"] for rec in clean)

    # No XLSX anywhere in the output dir.
    assert not list(output_dir.glob("*.xlsx")), "XLSX output must not be produced"


# --------------------------------------------------------------------- #
# genai-data-augmentation
# --------------------------------------------------------------------- #
def test_augmentation_writes_jsonl_and_train_no_xlsx(tmp_path, fake_augmentation):
    dataset_path = tmp_path / "dataset.jsonl"
    _write_jsonl(
        dataset_path,
        [
            {"Tekst": "text-0", "label": "cat"},
            {"Tekst": "text-1", "label": "cat"},
            {"Tekst": "text-2", "label": "dog"},
        ],
    )

    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(
        "Augment {CLASS_LIST_PLACEHOLDER}. Give {SAMPLES_PER_CLASS_PLACEHOLDER} examples.\n"
        "{CLASS_EXAMPLES_PLACEHOLDER}",
        encoding="utf-8",
    )

    app = GenAIDataAugmentationApp(
        dataset_path=dataset_path,
        prompt_path=prompt_file,
        labels=["cat"],
        llm_router_url="http://localhost:8080",
        model_name="gpt-oss:120b",
        temperature=0.7,
        n_samples=5,
        n_examples=3,
        samples_as_examples=5,
        batch_save_size=5,
        dry_run=False,
        output_dir=None,
        verbose=False,
        num_workers=2,
        text_column_name="Tekst",
        label_column_name="label",
        retry_attempts=2,
        retry_wait=0.0,
    )
    app.run()

    aug_out = tmp_path / "dataset_augmented.jsonl"
    train_out = tmp_path / "dataset_augmented-train.jsonl"
    assert aug_out.is_file()
    assert train_out.is_file()

    records = _read_jsonl(aug_out)
    # Only the two "cat" records are processed (dog is filtered out).
    assert {r["original_text"] for r in records} == {"text-0", "text-1"}
    assert all(r["labels"] == ["cat"] for r in records)
    # The parsed augmented payload is merged into the record.
    assert all(r.get("augmented_examples") == ["ex-1", "ex-2"] for r in records)

    train = _read_jsonl(train_out)
    # Each of the 2 records contributes 2 augmented examples.
    assert len(train) == 4
    assert all(t["labels"] == ["cat"] for t in train)

    # No XLSX anywhere in the dataset dir.
    assert not list(tmp_path.glob("*.xlsx")), "XLSX output must not be produced"


# --------------------------------------------------------------------- #
# retry helper
# --------------------------------------------------------------------- #
def test_with_retries_succeeds_on_nth_attempt():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError("boom")
        return "ok"

    result = with_retries(flaky, attempts=5, wait=0.0)
    assert result == "ok"
    assert calls["n"] == 3


def test_with_retries_raises_after_exceeding_attempts():
    calls = {"n": 0}

    def always_fail():
        calls["n"] += 1
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError, match="nope"):
        with_retries(always_fail, attempts=3, wait=0.0)
    assert calls["n"] == 3


def test_with_retries_single_attempt():
    calls = {"n": 0}

    def always_fail():
        calls["n"] += 1
        raise ValueError("x")

    with pytest.raises(ValueError):
        with_retries(always_fail, attempts=1, wait=0.0)
    assert calls["n"] == 1


def test_with_retries_propagates_non_retriable_immediately():
    calls = {"n": 0}

    def raise_type_error():
        calls["n"] += 1
        raise TypeError("not retriable")

    with pytest.raises(TypeError):
        with_retries(
            raise_type_error,
            attempts=5,
            wait=0.0,
            retry_on=(ValueError,),
        )
    assert calls["n"] == 1


def test_with_retries_invalid_attempts():
    with pytest.raises(ValueError):
        with_retries(lambda: 1, attempts=0)


# --------------------------------------------------------------------- #
# --verbose / logging
# --------------------------------------------------------------------- #
def test_setup_logging_levels_and_idempotency():
    from llm_router_cli.log_utils import setup_logging

    root = logging.getLogger()
    original = (root.level, list(root.handlers))
    added = []
    try:
        setup_logging(verbose=False)
        assert root.level == logging.INFO
        n_handlers = len(root.handlers)
        assert n_handlers >= 1
        setup_logging(verbose=False)  # idempotent: no handler duplication
        assert len(root.handlers) == n_handlers
        setup_logging(verbose=True)
        assert root.level == logging.DEBUG
        assert len(root.handlers) == n_handlers
        for h in root.handlers[n_handlers - len(added) :]:
            added.append(h)
    finally:
        for h in list(root.handlers):
            if h not in original[1]:
                root.removeHandler(h)
        root.setLevel(original[0])
        root.handlers[:] = original[1]


def test_shorten_collapses_lines_and_truncates():
    from llm_router_cli.log_utils import shorten

    assert shorten("hello") == "hello"
    assert shorten("a" * 300, 20).endswith("…")
    assert len(shorten("a" * 300, 20)) == 20
    assert "\n" not in shorten("line1\nline2", 100)


def test_verbose_shows_per_task_and_llm_detail(
    tmp_path, caplog, fake_conversation, fake_version
):
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    (dataset_dir / "data.jsonl").write_text(
        "\n".join(json.dumps({"Tekst": f"t{i}"}) for i in range(4)) + "\n",
        encoding="utf-8",
    )
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "feature1.prompt").write_text("Classify.", encoding="utf-8")
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    app = GenAIClassifierApp(
        dataset_dir=dataset_dir,
        prompts_dir=prompts_dir,
        llm_router_url="http://localhost:8080",
        model_name="m",
        temperature=0.0,
        batch_save_size=5,
        dry_run=False,
        output_dir=output_dir,
        verbose=True,
        num_workers=2,
        n_sample=None,
        dataset_paths=[],
        text_column_name="Tekst",
    )
    with caplog.at_level(logging.DEBUG):
        app.run()

    messages = [r.getMessage() for r in caplog.records]
    # pipeline-level detail (what is happening per task)
    assert any(m.startswith("Task done in") for m in messages), messages
    # LLM-level detail (what is sent / what comes back)
    assert any("Classifying (feature=" in m for m in messages), messages
    assert any("LLM raw response" in m for m in messages), messages
    # secrets must never leak into logs
    assert not any("llm_router_token" in m and "token=" in m for m in messages)


def test_verbose_config_dump_masks_token(
    tmp_path, caplog, fake_conversation, fake_version
):
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    (dataset_dir / "data.jsonl").write_text(
        json.dumps({"Tekst": "t1"}) + "\n", encoding="utf-8"
    )
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "feature1.prompt").write_text("Classify.", encoding="utf-8")
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    secret = "super-secret-token-123"
    app = GenAIClassifierApp(
        dataset_dir=dataset_dir,
        prompts_dir=prompts_dir,
        llm_router_url="http://localhost:8080",
        model_name="m",
        llm_router_token=secret,
        temperature=0.0,
        batch_save_size=5,
        dry_run=False,
        output_dir=output_dir,
        verbose=True,
        num_workers=1,
        n_sample=None,
        dataset_paths=[],
        text_column_name="Tekst",
    )
    with caplog.at_level(logging.DEBUG):
        app.run()

    all_text = "\n".join(r.getMessage() for r in caplog.records)
    assert secret not in all_text, "the token must never appear in logs"
    assert "'llm_router_token': '***'" in all_text


# --------------------------------------------------------------------- #
# classifier edges
# --------------------------------------------------------------------- #
def _classifier_app(tmp_path, **overrides):
    dataset_dir = tmp_path / "ds"
    dataset_dir.mkdir(exist_ok=True)
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(exist_ok=True)
    kwargs = dict(
        dataset_dir=dataset_dir,
        prompts_dir=prompts_dir,
        llm_router_url="http://localhost:8080",
        model_name="m",
        n_sample=50,
    )
    kwargs.update(overrides)
    return GenAIClassifierApp(**kwargs)


class TestClassifierEdges:
    def test_load_local_datasets_adds_extra_paths_once(self, tmp_path):
        app = _classifier_app(tmp_path)
        _write_jsonl(tmp_path / "ds" / "main.jsonl", [{"Tekst": "a"}])
        extra = tmp_path / "extra.jsonl"
        _write_jsonl(extra, [{"Tekst": "b"}])
        # The duplicate extra is skipped; the file is loaded exactly once.
        app.dataset_paths = [extra, extra]

        loaded = app._load_local_datasets()

        assert {item["name"] for item in loaded} == {"main", "extra"}

    def test_load_local_datasets_without_any_file(self, tmp_path):
        app = _classifier_app(tmp_path)
        app.dataset_paths = []
        assert app._load_local_datasets() == []

    def test_load_local_datasets_warns_on_missing_text_column(self, tmp_path):
        app = _classifier_app(tmp_path)
        _write_jsonl(tmp_path / "ds" / "other.jsonl", [{"inny": "x"}])

        loaded = app._load_local_datasets()

        assert len(loaded) == 1
        assert loaded[0]["fields"] == ["inny"]

    def test_parse_llm_json_returns_none_on_garbage(self):
        assert GenAIClassifierApp._parse_llm_json("not json at all") is None

    def test_iter_jsonl_skips_blank_malformed_and_non_dict(self, tmp_path):
        path = tmp_path / "recs.jsonl"
        path.write_text('{"a": 1}\n\n{broken\n[1, 2]\n', encoding="utf-8")
        records = list(GenAIClassifierApp._iter_jsonl(path))
        assert records == [{"a": 1}]

    def test_load_existing_texts_backfills_aug_file(self, tmp_path):
        app = _classifier_app(tmp_path)
        out_path = tmp_path / "ds.jsonl"
        _write_jsonl(
            out_path,
            [
                {
                    "text": "t1",
                    "field": "f1",
                    "features": [{"name": "g", "response": {"exists": True}}],
                },
                {
                    "text": "t2",
                    "field": "f2",
                    "features": [{"name": "h", "response": {"class": "cat"}}],
                },
                {"no_text": 1},
            ],
        )

        seen = app._load_existing_texts(out_path)

        assert seen == {("f1", "t1"), ("f2", "t2")}
        aug_path = tmp_path / "ds_clean_labels.jsonl"
        backfilled = _read_jsonl(aug_path)
        assert {rec["original_field"] for rec in backfilled} == {"f1", "f2"}
        assert [rec["labels"] for rec in backfilled] == [["g"], ["cat"]]

    def test_load_existing_texts_without_file(self, tmp_path):
        app = _classifier_app(tmp_path)
        assert app._load_existing_texts(tmp_path / "missing.jsonl") == set()

    def test_extract_labels_covers_both_response_shapes(self):
        labels = GenAIClassifierApp._extract_labels(
            [
                {"name": "g", "response": {"exists": True}},
                {"name": "h", "response": {"class": "cat"}},
                {"name": "i", "response": {"exists": False}},
                {"name": "j", "response": {}},
            ]
        )
        assert labels == ["g", "cat"]

    def test_classify_gives_up_after_retries(self, monkeypatch):
        import llm_router_cli.util.genai_classifier as clf_mod

        monkeypatch.setattr(clf_mod, "_ADDITIONAL_PROMPT_JSON", " BE STRICT ")
        # A plain instance is enough — _classify_text touches no directories.
        app = GenAIClassifierApp(
            dataset_dir=Path("/tmp"),
            prompts_dir=Path("/tmp"),
            llm_router_url="http://localhost:8080",
            model_name="m",
        )
        client = mock.Mock()
        client.extended_conversation_with_model.return_value = _FakeConvResponse(
            "garbage"
        )
        prompt_handler = mock.Mock()
        prompt_handler.get_prompt.return_value = "P"

        result = app._classify_text(
            client,
            prompt_handler,
            "some text",
            "feat",
            retry_when_invalid_json=2,
        )

        assert result == {}
        assert client.extended_conversation_with_model.call_count == 2

    def test_validate_directory_errors(self, tmp_path):
        with pytest.raises(ValueError, match="Dataset directory"):
            _classifier_app(tmp_path, dataset_dir=tmp_path / "nope")._validate()
        with pytest.raises(ValueError, match="Prompts directory"):
            _classifier_app(tmp_path, prompts_dir=tmp_path / "nope")._validate()
        with pytest.raises(ValueError, match="Output directory is not given"):
            _classifier_app(tmp_path, output_dir=None)._validate()
        app = _classifier_app(tmp_path, output_dir=tmp_path / "out")
        app.output_dir = tmp_path / "missing-out"
        with pytest.raises(ValueError, match="Output directory does not exist"):
            app._validate()

    def test_process_dataset_samples_and_resumes(self, tmp_path):
        import queue as queue_mod

        app = _classifier_app(tmp_path, n_sample=None)
        ds_item = {
            "name": "ds",
            "fields": ["Tekst", "empty"],
            "dataset": [{"Tekst": "a"}, {"Tekst": "b"}],
        }
        out_path = tmp_path / "ds" / "ds.jsonl"
        _write_jsonl(out_path, [{"text": "a", "field": "Tekst"}])

        task_q = queue_mod.Queue()
        app._process_dataset(ds_item, task_q)

        tasks = list(task_q.queue)
        assert len(tasks) == 1
        assert tasks[0][1] == "Tekst" and tasks[0][2] == "b"


# --------------------------------------------------------------------- #
# translate edges
# --------------------------------------------------------------------- #
class TestTranslateEdges:
    def test_batch_texts_without_batching(self, fake_translate):
        app = TranslateApp(**_translate_kwargs(["d.jsonl"]))
        app.batch_size = 0
        assert app._batch_texts(["a"]) == [["a"]]
        assert app._batch_texts([]) == []

    def test_translate_batches_multithreaded(self, fake_translate):
        app = TranslateApp(**_translate_kwargs(["d.jsonl"]))
        app.num_workers = 2
        app.batch_size = 1

        result = app._translate_batches([["a"], ["b", "c"]])

        assert result == ["TR:a", "TR:b", "TR:c"]

    def test_run_without_dataset_paths_raises(self, fake_translate):
        app = TranslateApp(**_translate_kwargs([]))
        with pytest.raises(ValueError, match="No dataset paths"):
            app.run()


# --------------------------------------------------------------------- #
# augmentation edges
# --------------------------------------------------------------------- #
def _aug_app(tmp_path, **overrides):
    dataset_path = tmp_path / "dataset.jsonl"
    if not dataset_path.is_file():
        _write_jsonl(
            dataset_path,
            [{"Tekst": "text-0", "label": "cat"}],
        )
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("P {CLASS_LIST_PLACEHOLDER}", encoding="utf-8")
    kwargs = dict(
        dataset_path=dataset_path,
        prompt_path=prompt_file,
        labels=["cat"],
        llm_router_url="http://localhost:8080",
        model_name="m",
        num_workers=1,
        batch_save_size=5,
    )
    kwargs.update(overrides)
    return GenAIDataAugmentationApp(**kwargs), dataset_path, prompt_file


class TestAugmentationEdges:
    def test_parsed_augmented_returns_none_on_garbage(self):
        from llm_router_cli.util.genai_data_augmentation import AugmentedRecord

        rec = AugmentedRecord(
            original_text="t", labels=["l"], augmented_text="plain words"
        )
        assert rec._parsed_augmented() is None
        data = rec.to_dict()
        assert data["augmented_text"] == "plain words"

    def test_to_dict_keeps_a_json_array(self):
        from llm_router_cli.util.genai_data_augmentation import AugmentedRecord

        rec = AugmentedRecord(
            original_text="t", labels=["l"], augmented_text="[1, 2]"
        )
        assert rec.to_dict()["augmented_results"] == [1, 2]

    def test_load_dataset_requires_the_text_column(self, tmp_path):
        dataset = tmp_path / "dataset.jsonl"
        _write_jsonl(dataset, [{"only_label": "cat"}])
        app, _, _ = _aug_app(tmp_path, dataset_path=dataset)
        with pytest.raises(ValueError, match="not found in dataset"):
            app._load_dataset()

    def test_load_dataset_warns_about_a_missing_label_column(self, tmp_path):
        dataset = tmp_path / "dataset.jsonl"
        _write_jsonl(dataset, [{"Tekst": "t"}])
        app, _, _ = _aug_app(tmp_path, dataset_path=dataset)
        records = app._load_dataset()
        assert records == [{"Tekst": "t"}]

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("['a', 'b']", ["a", "b"]),
            ("[broken]", "[broken]"),
            ("cat", "cat"),
        ],
    )
    def test_coerce_label_value(self, raw, expected):
        from llm_router_cli.util.genai_data_augmentation import (
            GenAIDataAugmentationApp as A,
        )

        assert A._coerce_label_value(raw) == expected

    def test_label_matching_helpers(self, tmp_path):
        app, _, _ = _aug_app(tmp_path)
        assert app._matches_label(["cat", "dog"], "cat") is True
        assert app._matches_label(["cat", "dog"], "fish") is False
        assert app._matches_label(" cat ", "cat") is True
        assert app._normalize_labels([" cat ", "dog"]) == ["cat"]

    def test_validate_requires_both_files(self, tmp_path):
        app, _, _ = _aug_app(tmp_path)
        app.dataset_path = tmp_path / "missing.jsonl"
        with pytest.raises(ValueError, match="Dataset file"):
            app._validate()

        app2, _, _ = _aug_app(tmp_path, prompt_path=tmp_path / "no.txt")
        with pytest.raises(ValueError, match="Prompt file"):
            app2._validate()

    def test_build_task_queue_without_matching_samples(self, tmp_path):
        app, _, _ = _aug_app(tmp_path, labels=["ghost"])
        task_q = app._build_task_queue()
        assert task_q.empty()
        assert app._all_samples_info == ""

    def test_process_swallows_a_failing_augment(self, tmp_path):
        app, _, _ = _aug_app(tmp_path)

        def boom(*args, **kwargs):
            raise RuntimeError("llm down")

        app._augment_text = boom
        result = app._process(
            mock.Mock(),
            ("prompt", "samples"),
            tmp_path / "out.jsonl",
            ["cat"],
            "t",
        )
        assert result is None

    def test_flush_aux_handles_string_dict_and_junk_examples(self, tmp_path):
        from llm_router_cli.util.genai_data_augmentation import (
            AugmentedRecord,
        )

        out_path = tmp_path / "ds_augmented.jsonl"
        records = [
            AugmentedRecord(
                original_text="t1",
                labels=["cat"],
                augmented_text='{"augmented_examples": "not-a-list"}',
            ),
            AugmentedRecord(
                original_text="t2",
                labels=["dog"],
                augmented_text=(
                    '{"augmented_examples": ["ex", '
                    '{"text": "t3", "labels": ["owl"]}]}'
                ),
            ),
        ]
        app, _, _ = _aug_app(tmp_path)
        app._flush_aux(out_path, records)

        train = _read_jsonl(tmp_path / "ds_augmented-train.jsonl")
        assert train == [
            {"text": "ex", "labels": ["dog"]},
            {"text": "t3", "labels": ["owl"]},
        ]
