"""Tests for the Virginia Tech ARC backend. No network: requests.post/get are replaced."""

import json
import os

import pytest
import requests

from pygatos.config import GATOSConfig, LLMConfig
from pygatos.llm import arc
from pygatos.llm.arc import ARCBackend, ARCError, DEFAULT_BASE_URL, DEFAULT_MODEL
from pygatos.provenance import LLMCallRecorder
from pygatos.utils import load_env_file

FAKE_KEY = "sk-test-not-a-real-key"


class FakeResponse:
    def __init__(self, status=200, body=None, headers=None, text=None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = text if text is not None else json.dumps(body if body is not None else {})

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


def ok(content, usage=None):
    return FakeResponse(200, {"choices": [{"message": {"content": content}}],
                              "usage": usage or {"prompt_tokens": 7, "completion_tokens": 3}})


class Transport:
    """Queue of responses (or exceptions) handed out by a fake requests.post."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def transport(monkeypatch):
    def install(*responses):
        t = Transport(*responses)
        monkeypatch.setattr(requests, "post", t.post)
        return t
    monkeypatch.setattr(arc.time, "sleep", lambda s: sleeps.append(s))
    return install


sleeps: list = []


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    sleeps.clear()
    monkeypatch.delenv(arc.API_KEY_ENV, raising=False)
    monkeypatch.delenv(arc.BASE_URL_ENV, raising=False)
    monkeypatch.chdir(tmp_path)   # so no real .env in the repo is ever read


# --- request shape -------------------------------------------------------------------------


def test_request_goes_to_chat_completions_with_bearer_key(transport):
    t = transport(ok("hello"))
    llm = ARCBackend(api_key=FAKE_KEY)

    assert llm.generate("hi", system="be brief") == "hello"

    call = t.calls[0]
    assert call["url"] == f"{DEFAULT_BASE_URL}/chat/completions"
    assert call["headers"]["Authorization"] == f"Bearer {FAKE_KEY}"
    assert call["json"]["model"] == DEFAULT_MODEL
    assert call["json"]["stream"] is False
    assert call["json"]["messages"] == [
        {"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
    assert "response_format" not in call["json"]


def test_explicit_zero_temperature_is_sent(transport):
    t = transport(ok("x"))
    ARCBackend(api_key=FAKE_KEY, temperature=0.7).generate("hi", temperature=0.0)

    assert t.calls[0]["json"]["temperature"] == 0.0


def test_max_tokens_is_capped_at_the_non_streaming_limit(transport):
    t = transport(ok("x"))
    ARCBackend(api_key=FAKE_KEY).generate("hi", max_tokens=50_000)

    assert t.calls[0]["json"]["max_tokens"] == arc.MAX_NON_STREAMING_TOKENS


def test_seed_and_reasoning_effort_are_sent_only_when_set(transport):
    t = transport(ok("x"), ok("x"))
    ARCBackend(api_key=FAKE_KEY).generate("hi")
    ARCBackend(api_key=FAKE_KEY, seed=11, reasoning_effort="high").generate("hi")

    assert "seed" not in t.calls[0]["json"] and "reasoning_effort" not in t.calls[0]["json"]
    assert t.calls[1]["json"]["seed"] == 11
    assert t.calls[1]["json"]["reasoning_effort"] == "high"


# --- JSON ----------------------------------------------------------------------------------


def test_generate_json_requests_json_mode_and_parses(transport):
    t = transport(ok('{"is_novel": true}'))

    assert ARCBackend(api_key=FAKE_KEY).generate_json("p", system="s") == {"is_novel": True}
    assert t.calls[0]["json"]["response_format"] == {"type": "json_object"}
    assert "valid JSON only" in t.calls[0]["json"]["messages"][0]["content"]


def test_generate_json_strips_reasoning_and_fences(transport):
    transport(ok('<think>{"not": "this"}</think>\n```json\n{"a": 1}\n```'))

    assert ARCBackend(api_key=FAKE_KEY).generate_json("p") == {"a": 1}


def test_generate_json_retries_unparseable_then_raises(transport):
    t = transport(ok("not json"), ok(""), ok("still not"))

    with pytest.raises(ValueError):
        ARCBackend(api_key=FAKE_KEY).generate_json("p")
    assert len(t.calls) == 3
    assert "CRITICAL" in t.calls[1]["json"]["messages"][0]["content"]


def test_rejected_response_format_is_dropped_for_the_session(transport):
    t = transport(FakeResponse(400, {"detail": "response_format is not supported"}),
                  ok('{"a": 1}'), ok('{"b": 2}'))
    llm = ARCBackend(api_key=FAKE_KEY)

    assert llm.generate_json("p") == {"a": 1}
    assert llm.generate_json("p") == {"b": 2}
    assert "response_format" in t.calls[0]["json"]
    assert "response_format" not in t.calls[1]["json"]
    assert "response_format" not in t.calls[2]["json"]
    assert llm.json_mode is False


# --- errors and retries --------------------------------------------------------------------


def test_busy_response_waits_as_long_as_the_service_says(transport):
    t = transport(
        FakeResponse(429, {"error": {"code": "user_concurrent", "retry_after_s": 7}}),
        FakeResponse(503, {"error": {"code": "queue_timeout"}}, headers={"Retry-After": "12"}),
        ok("done"),
    )
    llm = ARCBackend(api_key=FAKE_KEY)

    assert llm.generate("hi") == "done"
    assert sleeps == [7.0, 12.0]
    assert len(t.calls) == 3 and llm.n_retries == 2


def test_queue_timeout_without_a_hint_waits_about_thirty_seconds(transport):
    transport(FakeResponse(503, {"error": {"code": "queue_timeout"}}), ok("done"))

    ARCBackend(api_key=FAKE_KEY).generate("hi")

    assert sleeps == [30.0]


@pytest.mark.parametrize("status, body, code", [
    (401, {"detail": "Not authenticated"}, None),
    (413, {"error": {"code": "buffered_max_tokens_exceeded", "message": "too long"}},
     "buffered_max_tokens_exceeded"),
])
def test_request_errors_are_not_retried(transport, status, body, code):
    t = transport(FakeResponse(status, body))

    with pytest.raises(ARCError) as exc:
        ARCBackend(api_key=FAKE_KEY).generate("hi")

    assert exc.value.status == status and exc.value.code == code
    assert len(t.calls) == 1 and sleeps == []


def test_gives_up_after_max_retries(transport):
    t = transport(*[FakeResponse(429, {"error": {"code": "queue_full"}}) for _ in range(3)])

    with pytest.raises(ARCError) as exc:
        ARCBackend(api_key=FAKE_KEY, max_retries=3).generate("hi")

    assert exc.value.status == 429 and len(t.calls) == 3


def test_network_errors_are_retried(transport):
    t = transport(requests.Timeout("slow"), ok("done"))

    assert ARCBackend(api_key=FAKE_KEY).generate("hi") == "done"
    assert len(t.calls) == 2


def test_missing_key_fails_without_sending_anything(transport):
    t = transport(ok("x"))
    llm = ARCBackend()

    assert llm.is_available() is False
    with pytest.raises(ARCError, match=arc.API_KEY_ENV):
        llm.generate("hi")
    assert t.calls == []


def test_errors_and_stats_never_contain_the_key(transport):
    transport(FakeResponse(401, {"detail": "Not authenticated"}))
    llm = ARCBackend(api_key=FAKE_KEY)

    with pytest.raises(ARCError) as exc:
        llm.generate("hi")

    assert FAKE_KEY not in str(exc.value)
    assert FAKE_KEY not in json.dumps(llm.get_stats())
    assert FAKE_KEY not in repr(llm)


# --- availability --------------------------------------------------------------------------


def test_is_available_checks_the_models_endpoint(monkeypatch):
    seen = {}

    def fake_get(url, headers=None, timeout=None):
        seen["url"], seen["auth"] = url, headers["Authorization"]
        return FakeResponse(200, {"data": [{"id": "gpt-oss-120b"}]})

    monkeypatch.setattr(requests, "get", fake_get)
    llm = ARCBackend(api_key=FAKE_KEY)

    assert llm.is_available() is True
    assert seen == {"url": f"{DEFAULT_BASE_URL}/models", "auth": f"Bearer {FAKE_KEY}"}
    assert llm.list_models() == ["gpt-oss-120b"]


def test_is_available_is_false_for_a_rejected_key(monkeypatch):
    monkeypatch.setattr(requests, "get",
                        lambda *a, **k: FakeResponse(401, {"detail": "Not authenticated"}))

    assert ARCBackend(api_key=FAKE_KEY).is_available() is False


# --- configuration -------------------------------------------------------------------------


def test_config_creates_an_arc_backend_with_arc_defaults(monkeypatch):
    monkeypatch.setenv(arc.API_KEY_ENV, FAKE_KEY)
    config = GATOSConfig()
    config.llm.backend = "arc"
    config.llm.seed = 5

    llm = config.llm.create_backend()

    assert isinstance(llm, ARCBackend)
    assert llm.model_name == DEFAULT_MODEL       # not the Ollama default model name
    assert llm.base_url == DEFAULT_BASE_URL      # not the Ollama default address
    assert llm.seed == 5
    assert llm._api_key == FAKE_KEY


def test_config_model_and_base_url_are_honoured_when_set():
    config = LLMConfig(backend="arc", model="GLM-5.3", base_url="https://example.test/api/v1/",
                       api_key=FAKE_KEY)

    llm = config.create_backend()

    assert llm.model_name == "GLM-5.3"
    assert llm.base_url == "https://example.test/api/v1"


def test_key_is_read_from_a_dotenv_file_in_the_working_directory(tmp_path):
    (tmp_path / ".env").write_text(f'# comment\nexport {arc.API_KEY_ENV}="{FAKE_KEY}"\n')

    assert ARCBackend()._api_key == FAKE_KEY


# --- .env loader ---------------------------------------------------------------------------


def test_load_env_file_parses_and_reports_names_only(tmp_path, monkeypatch):
    monkeypatch.delenv("PYGATOS_T1", raising=False)
    monkeypatch.delenv("PYGATOS_T2", raising=False)
    monkeypatch.setenv("PYGATOS_T3", "already-set")
    env = tmp_path / "custom.env"
    env.write_text("# c\n\nPYGATOS_T1=plain\nPYGATOS_T2='quoted value'\nPYGATOS_T3=new\nnot a line\n")

    loaded = load_env_file(env)

    assert loaded == ["PYGATOS_T1", "PYGATOS_T2"]
    assert os.environ["PYGATOS_T1"] == "plain"
    assert os.environ["PYGATOS_T2"] == "quoted value"
    assert os.environ["PYGATOS_T3"] == "already-set"   # the environment wins


def test_load_env_file_missing_is_not_an_error(tmp_path):
    assert load_env_file(tmp_path / "nope.env") == []


# --- provenance ----------------------------------------------------------------------------


def test_call_recorder_sees_every_json_attempt_and_the_options_sent(transport, tmp_path):
    transport(ok("not json"), ok('{"a": 1}'))
    llm = ARCBackend(api_key=FAKE_KEY, seed=3)
    log = tmp_path / "calls.jsonl"

    with LLMCallRecorder(log) as recorder:
        recorder.attach(llm)
        assert llm.generate_json("p", temperature=0.0) == {"a": 1}

    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(records) == 2
    assert records[0]["options_sent"] == {"temperature": 0.0, "max_tokens": 2048, "seed": 3}
    assert FAKE_KEY not in log.read_text()
