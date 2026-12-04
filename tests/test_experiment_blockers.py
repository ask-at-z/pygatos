"""Regression tests for defects that silently distorted experiment results.

Each test names the failure it guards against. None needs a model or network: the LLM and
embedder are fakes.
"""

import builtins
import hashlib
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from pygatos import GATOSConfig, GATOSPipeline
from pygatos.cache import CacheManager
from pygatos.cli import create_output_dir
from pygatos.config import ThemeConfig
from pygatos.core.codebook import Code, Codebook, NOVELTY_ERROR_STAGE
from pygatos.core.reducer import DimensionalityReducer
from pygatos.generation.code_suggester import CodeSuggester
from pygatos.generation.novelty_evaluator import NoveltyEvaluator
from pygatos.generation.theme_generator import ThemeGenerator
from pygatos.prompts import format_texts_for_prompt


class FakeEmbedder:
    """Looks vectors up by text; unknown texts get a stable pseudo-random unit vector."""

    def __init__(self, table=None, dim=8):
        self.table = table or {}
        self.dim = dim

    def embed(self, texts, show_progress=False):
        if isinstance(texts, str):
            texts = [texts]
        rows = []
        for t in texts:
            if t in self.table:
                v = np.asarray(self.table[t], dtype=float)
            else:
                seed = int.from_bytes(hashlib.sha256(t.encode("utf-8")).digest()[:4], "little")
                v = np.random.default_rng(seed).normal(size=self.dim)
            rows.append(v / np.linalg.norm(v))
        return np.vstack(rows)


class FakeLLM:
    model_name = "fake"

    def __init__(self, respond):
        self.respond = respond
        self.calls = 0

    def generate_json(self, prompt, system=None, temperature=None, max_tokens=None):
        self.calls += 1
        return self.respond(prompt)

    def generate(self, prompt, system=None, temperature=None, max_tokens=None):
        return ""

    def is_available(self):
        return True


def _timeout(prompt):
    raise TimeoutError("simulated timeout")


# --- embedding cache -----------------------------------------------------------------------


def test_embedding_cache_does_not_serve_a_reordered_input(tmp_path):
    cache = CacheManager(cache_dir=str(tmp_path))
    cache.set_embedding(["alpha", "beta", "gamma"], np.eye(3), "model")

    assert cache.get_embedding(["gamma", "alpha", "beta"], "model") is None
    np.testing.assert_array_equal(
        cache.get_embedding(["alpha", "beta", "gamma"], "model"), np.eye(3)
    )


# --- cluster prompt ------------------------------------------------------------------------


def test_truncated_cluster_prompt_reports_the_real_number_omitted():
    out = format_texts_for_prompt([f"t{i}" for i in range(35)], max_texts=20)

    assert out.splitlines()[-1] == "... and 15 more"
    assert out.count("\n- ") + 1 == 20


def test_untruncated_cluster_prompt_has_no_omission_note():
    assert "more" not in format_texts_for_prompt(["a", "b"], max_texts=20)


# --- config --------------------------------------------------------------------------------


def test_from_dict_builds_a_theme_config():
    cfg = GATOSConfig.from_dict({"theme": {"refine_after_generation": True}})

    assert isinstance(cfg.theme, ThemeConfig)
    assert cfg.theme.refine_after_generation is True


# --- novelty gate --------------------------------------------------------------------------


@pytest.mark.parametrize("raw, expected_stage, expected_novel", [
    ("false", "stage2_reject", False),
    ("False", "stage2_reject", False),
    ("true", "stage2_accept", True),
    (False, "stage2_reject", False),
    (True, "stage2_accept", True),
])
def test_string_verdicts_are_parsed_not_truth_tested(raw, expected_stage, expected_novel):
    evaluator = NoveltyEvaluator(FakeLLM(lambda p: {"is_novel": raw, "reasoning": "r"}),
                                 FakeEmbedder())
    codebook = Codebook()
    first = Code("A", "a def")
    evaluator.evaluate(first, codebook)
    codebook.add_code(first)

    result = evaluator.evaluate(Code("B", "b def"), codebook)

    assert result.stage == expected_stage
    assert result.is_novel is expected_novel


@pytest.mark.parametrize("response", [{}, {"is_novel": "maybe"}, {"is_novel": None}])
def test_missing_or_unreadable_verdict_is_an_error_not_a_judgment(response):
    evaluator = NoveltyEvaluator(FakeLLM(lambda p: response), FakeEmbedder())
    codebook = Codebook()
    first = Code("A", "a def")
    evaluator.evaluate(first, codebook)
    codebook.add_code(first)

    result = evaluator.evaluate(Code("B", "b def"), codebook)

    assert result.stage == NOVELTY_ERROR_STAGE
    assert result.is_novel is False


def test_a_failed_llm_call_does_not_auto_reject_later_similar_codes():
    """B errors in Stage 2. B2 is near-identical to B; it must still reach the LLM."""
    table = {
        "A: a": [1, 0, 0, 0, 0, 0, 0, 0],
        "B: b": [0, 1, 0, 0, 0, 0, 0, 0],
        "B2: b again": [0, 0.99, 0.1, 0, 0, 0, 0, 0],
    }
    state = {"fail": True}

    def respond(prompt):
        if state["fail"]:
            raise TimeoutError("simulated timeout")
        return {"is_novel": True, "reasoning": "distinct"}

    llm = FakeLLM(respond)
    evaluator = NoveltyEvaluator(llm, FakeEmbedder(table))
    codebook = Codebook()

    stages = {}
    for name, definition in [("A", "a"), ("B", "b")]:
        code = Code(name, definition)
        result = evaluator.evaluate(code, codebook)
        codebook.add_code(code, accepted=result.is_novel)
        stages[name] = result.stage
    assert stages == {"A": "first_code", "B": NOVELTY_ERROR_STAGE}

    state["fail"] = False
    b2 = Code("B2", "b again")
    result = evaluator.evaluate(b2, codebook)

    assert result.stage == "stage2_accept"   # not stage1_auto_reject
    assert llm.calls == 2


def test_errored_codes_are_not_shown_to_the_judge_as_prior_rejections():
    table = {
        "A: a": [1, 0, 0, 0, 0, 0, 0, 0],
        "B: b": [0, 1, 0, 0, 0, 0, 0, 0],
        "C: c": [0, 0.7, 0.7, 0, 0, 0, 0, 0],
    }
    prompts = []

    def respond(prompt):
        prompts.append(prompt)
        if len(prompts) == 1:
            raise TimeoutError("simulated timeout")
        return {"is_novel": True, "reasoning": "r"}

    evaluator = NoveltyEvaluator(FakeLLM(respond), FakeEmbedder(table))
    codebook = Codebook()
    for name, definition in [("A", "a"), ("B", "b"), ("C", "c")]:
        code = Code(name, definition)
        result = evaluator.evaluate(code, codebook)
        codebook.add_code(code, accepted=result.is_novel)

    assert "LLM evaluation failed" not in prompts[-1]
    assert "PREVIOUSLY REJECTED" not in prompts[-1]


def test_genuine_rejections_still_auto_reject_similar_codes():
    """The contagion fix is scoped to errors: a judged rejection keeps the published behavior."""
    table = {
        "A: a": [1, 0, 0, 0, 0, 0, 0, 0],
        "B: b": [0, 1, 0, 0, 0, 0, 0, 0],
        "B2: b again": [0, 0.99, 0.1, 0, 0, 0, 0, 0],
    }
    llm = FakeLLM(lambda p: {"is_novel": False, "reasoning": "redundant"})
    evaluator = NoveltyEvaluator(llm, FakeEmbedder(table))
    codebook = Codebook()

    stages = []
    for name, definition in [("A", "a"), ("B", "b"), ("B2", "b again")]:
        code = Code(name, definition)
        result = evaluator.evaluate(code, codebook)
        codebook.add_code(code, accepted=result.is_novel)
        stages.append(result.stage)

    assert stages == ["first_code", "stage2_reject", "stage1_auto_reject"]


# --- code suggestion -----------------------------------------------------------------------


def test_suggester_distinguishes_a_failed_call_from_an_empty_answer():
    failing = CodeSuggester(FakeLLM(_timeout))
    assert failing.suggest_codes(["x", "y"], cluster_id=3) == []
    assert "TimeoutError" in failing.last_error

    empty = CodeSuggester(FakeLLM(lambda p: {"codes": []}))
    assert empty.suggest_codes(["x", "y"], cluster_id=3) == []
    assert empty.last_error is None


def test_suggester_clears_the_error_after_a_successful_call():
    state = {"fail": True}

    def respond(prompt):
        if state["fail"]:
            raise TimeoutError("simulated timeout")
        return {"codes": [{"name": "N", "definition": "d"}]}

    suggester = CodeSuggester(FakeLLM(respond))
    suggester.suggest_codes(["x"])
    state["fail"] = False

    assert len(suggester.suggest_codes(["x"])) == 1
    assert suggester.last_error is None


# --- themes --------------------------------------------------------------------------------


def test_theme_generation_handles_a_two_code_codebook():
    codebook = Codebook()
    for name in ("A", "B"):
        codebook.add_code(Code(name, f"{name} def"))
    generator = ThemeGenerator(FakeLLM(lambda p: {"name": "T", "definition": "d"}),
                               FakeEmbedder())

    themes = generator.generate_themes(codebook)

    assert 1 <= len(themes) <= 2


def test_every_code_ends_up_under_a_theme_that_exists_when_the_theme_gate_fails():
    """Theme suggestions succeed but every theme-novelty call errors: all but the first theme
    are rejected with no merge target named. Their codes must not be left pointing at them."""
    codebook = Codebook()
    for i in range(12):
        codebook.add_code(Code(f"C{i}", f"def {i}"))
    names = (f"Theme{i}" for i in range(100))

    def respond(prompt):
        if "PROPOSED CODE" in prompt:
            raise TimeoutError("simulated timeout")
        return {"name": next(names), "definition": "d"}

    llm, embedder = FakeLLM(respond), FakeEmbedder()
    generator = ThemeGenerator(llm, embedder,
                               novelty_evaluator=NoveltyEvaluator(llm, embedder))

    generator.generate_themes(codebook)

    kept = {t.name for t in codebook.themes}
    assert codebook.rejected_themes, "scenario should reject at least one theme"
    assert [c.name for c in codebook.accepted_codes if c.theme not in kept] == []
    assert sum(len(t.codes) for t in codebook.themes) == 12
    for theme in codebook.rejected_themes:
        assert theme.metadata["merged_into"] in kept


# --- dimensionality reduction --------------------------------------------------------------


def test_reducer_falls_back_to_pca_with_a_warning_when_umap_is_missing(monkeypatch, caplog):
    real_import = builtins.__import__

    def no_umap(name, *args, **kwargs):
        if name == "umap":
            raise ImportError("No module named 'umap'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_umap)
    embeddings = np.random.default_rng(0).normal(size=(60, 100))
    reducer = DimensionalityReducer()

    with caplog.at_level(logging.WARNING, logger="pygatos.core.reducer"):
        reduced = reducer.fit_transform(embeddings)

    assert reduced.shape[0] == 60
    assert reducer.umap_applied is False
    assert reduced.shape[1] == reducer.pca_components
    assert "UMAP is SKIPPED" in caplog.text


# --- pipeline ------------------------------------------------------------------------------


def _pipeline(tmp_path, respond):
    config = GATOSConfig()
    config.cache.cache_dir = str(tmp_path / "cache")
    pipeline = GATOSPipeline(config=config)
    pipeline._llm = FakeLLM(respond)
    pipeline._embedder = FakeEmbedder()
    return pipeline


def _codes_then_accept(prompt):
    if "PROPOSED CODE" in prompt:
        return {"is_novel": True, "reasoning": "r"}
    return {"codes": [{"name": f"Code {abs(hash(prompt)) % 10**9}", "definition": "d"}]}


def test_pipeline_does_not_pin_the_cluster_count_across_datasets(tmp_path):
    pipeline = _pipeline(tmp_path, _codes_then_accept)
    small = pd.DataFrame({"text": [f"small text {i}" for i in range(30)]})
    large = pd.DataFrame({"text": [f"large text {i}" for i in range(200)]})
    kwargs = dict(text_column="text", skip_summarization=True, skip_dim_reduction=True,
                  generate_themes=False, verbose=False, collect_provenance=True)

    pipeline.generate_codebook(small, **kwargs)
    assert pipeline.config.clustering.n_clusters is None
    assert pipeline.provenance["pipeline_state"]["clustering"]["n_clusters_found"] == 10

    pipeline.generate_codebook(large, **kwargs)
    assert pipeline.provenance["pipeline_state"]["clustering"]["n_clusters_found"] == 20


def test_pipeline_records_clusters_lost_to_llm_failures(tmp_path, caplog):
    seen = {"n": 0}

    def respond(prompt):
        if "PROPOSED CODE" in prompt:
            return {"is_novel": True, "reasoning": "r"}
        seen["n"] += 1
        if seen["n"] <= 3:
            raise TimeoutError("simulated timeout")
        return {"codes": [{"name": f"Code {seen['n']}", "definition": "d"}]}

    pipeline = _pipeline(tmp_path, respond)
    data = pd.DataFrame({"text": [f"text {i}" for i in range(30)]})

    with caplog.at_level(logging.WARNING, logger="pygatos.pipeline"):
        codebook = pipeline.generate_codebook(
            data, text_column="text", skip_summarization=True, skip_dim_reduction=True,
            generate_themes=False, verbose=False)

    lost = codebook.metadata["clusters_without_codes"]
    assert len(lost) == 3
    assert {c["status"] for c in lost} == {"llm_error"}
    assert "3/10 clusters produced no codes" in caplog.text
    assert len(codebook.accepted_codes) == 7


# --- CLI -----------------------------------------------------------------------------------


def test_runs_started_in_the_same_minute_get_separate_output_dirs(tmp_path):
    stamp = datetime(2026, 12, 4, 10, 30, 15)

    dirs = [create_output_dir(tmp_path, stamp) for _ in range(4)]

    assert len(set(dirs)) == 4
    assert [d.name for d in dirs] == [
        "20261204-1030", "20261204-103015", "20261204-103015-2", "20261204-103015-3",
    ]
    assert all(d.is_dir() for d in dirs)
