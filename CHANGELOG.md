# Changelog

## Unreleased

### Added
- `ARCBackend` (`llm.backend = "arc"`): the Virginia Tech ARC LLM API, an on-premises
  OpenAI-compatible endpoint. Reads `VT_ARC_API_KEY` from the environment or a `.env` file,
  honours `llm.seed`, caps output at ARC's 8,000-token non-streaming limit, and retries
  busy responses (429/502/503/504) after the wait the service asks for. Every
  `generate_json` attempt goes through `generate`, so `LLMCallRecorder` logs them all.
- CLI: `--llm-backend` and `--llm-seed`; a `.env` file in the working directory is loaded
  at startup (`pygatos.utils.load_env_file`, no new dependency). `.env.example` added.
- CLI manifest records endpoint and usage counters for hosted backends (never credentials).

### Fixed
- Embedding cache key no longer sorts the texts: a reordered input used to be served the
  old order's rows, pairing each text with another text's vector. Entries written under the
  old key are simply never hit again.
- Novelty gate: a code whose Stage-2 LLM call failed (`stage2_error`) is no longer compared
  against in Stage 1 or shown to the judge as a prior rejection, so one timeout cannot
  auto-reject later similar codes. Judged rejections behave as before.
- Novelty gate: `is_novel` is parsed, not truth-tested (the string `"false"` used to be
  accepted as novel). A missing or unreadable verdict is now `stage2_error` rather than
  `stage2_reject`; the code is still rejected.
- Code suggestion: a failed LLM call is distinguishable from an empty answer
  (`CodeSuggester.last_error`); the pipeline records both in
  `codebook.metadata["clusters_without_codes"]` and warns, with or without provenance.
- Cluster prompts that exceed `max_texts_per_prompt` now state how many texts were omitted
  (the note always read "0 more"), and the pipeline warns how many points went unseen.
  **This changes the prompt text for clusters larger than the limit.**
- Theme generation: codes of a rejected theme are always merged into an accepted theme
  (nearest by embedding when the gate names none); a two-code codebook no longer crashes.
- `generate_codebook` no longer writes the resolved cluster count back into the config, so
  a pipeline reused on a second dataset recomputes it.
- `GATOSConfig.from_dict` builds a `ThemeConfig` for the `theme` key.
- `DimensionalityReducer.fit_transform` falls back to PCA with a prominent warning when
  `umap-learn` is missing instead of crashing; `umap_applied` reports which ran and is
  recorded in `pipeline_state.json`.
- CLI: runs started in the same minute get separate output directories.

## 0.2.0 — 2026-08-24

### Added
- `NoveltyConfig.policy` — first-class consolidation policy: `"reject-unless-distinct"`
  (published default, unchanged behavior) or `"keep-unless-duplicate"` (the validated
  recall repair; +0.25–0.27 ground-truth recall on two model stacks, codebook grows 3–8×).
  The repair prompts are a verbatim port of the validation harness's arm-B instrument;
  tests pin both policies' prompt text by SHA-256 so neither can drift silently.
  Also exposed as `pygatos run --novelty-policy`.
- `pygatos.diagnostics.compute_duplicate_rate` — LLM-judged true-duplicate rate
  (single-judge rule), the no-ground-truth deployment diagnostic for the repair's known
  duplication cost. Judge is caller-supplied (local Ollama supported for confidential
  corpora); instrument constants and judging prompt ported verbatim and SHA-pinned.
- Forward-path run provenance in the CLI: every run writes `manifest.json` (effective
  consolidation settings incl. prompt hashes, environment/git/Ollama/corpus metadata,
  resolved prompts) and `llm_calls.jsonl` via `LLMCallRecorder` (on by default,
  `--no-llm-log` to disable). The manifest is written at run start (`status:
  "in_progress"`) so killed runs still leave their settings on disk.
- `pygatos.provenance.consolidation_settings()` — reads the effective Step-7 settings off
  the live evaluator (policy, thresholds, comparison set, retrieval, temperature as
  requested + backend default, prompt SHA-256s); also embedded in
  `pipeline_state.json` when `collect_provenance=True`.

### Unchanged (deliberately)
- The default consolidation policy remains the published `"reject-unless-distinct"` and the
  stock V2 prompt text is byte-identical (now SHA-pinned). Flipping the default is a
  versioning decision to be made when the consolidation manuscript is public.
