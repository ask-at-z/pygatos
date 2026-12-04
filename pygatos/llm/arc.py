"""Virginia Tech ARC LLM backend (https://llm-api.arc.vt.edu, OpenAI-compatible).

ARC hosts open-weight models on university infrastructure behind an Open WebUI gateway.
Nothing leaves the university, and the service is approved for high-risk data, so it is the
on-premises alternative to a cloud backend when a corpus cannot be sent to a third party.

Service documentation: https://www.docs.arc.vt.edu/ai/011_llm_api_arc_vt_edu.html
"""

import json
import logging
import os
import re
import time
from typing import Optional

from pygatos.llm.base import BaseLLM

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://llm-api.arc.vt.edu/api/v1"
# gpt-oss-120b with reasoning_effort=low, as pre-configured by the service.
DEFAULT_MODEL = "gpt-oss-120b-thinking-low"
API_KEY_ENV = "VT_ARC_API_KEY"
BASE_URL_ENV = "VT_ARC_BASE_URL"

# ARC rejects a non-streaming request that asks for more output than this (HTTP 413).
MAX_NON_STREAMING_TOKENS = 8000

# Busy/unavailable responses that are worth retrying, with the default wait for each when the
# service does not say how long to wait. 503 means a fair-queued model timed out its queue;
# ARC's guidance is to wait about 30 seconds.
_RETRY_WAIT_S = {429: 5.0, 502: 5.0, 503: 30.0, 504: 10.0}

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_OLLAMA_DEFAULT_URL = "http://localhost:11434"


class ARCError(RuntimeError):
    """A request ARC refused. ``status`` is the HTTP status; ``code`` the service's reason."""

    def __init__(self, status: int, message: str, code: Optional[str] = None):
        super().__init__(f"ARC HTTP {status}" + (f" ({code})" if code else "") + f": {message}")
        self.status = status
        self.code = code


class ARCBackend(BaseLLM):
    """
    Backend for the Virginia Tech ARC LLM API.

    Example:
        >>> llm = ARCBackend(model="gpt-oss-120b-thinking-low")
        >>> llm.generate("What is the capital of France?")

    The API key is read from the ``VT_ARC_API_KEY`` environment variable (or a ``.env`` file
    in the working directory) unless passed as ``api_key``. Generate one at
    https://llm.arc.vt.edu under Settings > Account > API keys. Keys are personal: never
    commit or share one.

    Reasoning: every ARC chat model reasons before answering, and that reasoning is spent
    from the same ``max_tokens`` budget as the answer. GATOS never reads it, so the default
    model is the service's pre-configured low-effort variant. To use another effort, pick the
    matching model name (e.g. ``gpt-oss-120b`` is medium) or pass ``reasoning_effort``.

    Limits this backend respects: at most 8,000 output tokens per request (requests here are
    not streamed), and HTTP 429/502/503/504 are retried after the wait the service asks for.
    The pipeline sends one request at a time, well inside the 10-per-model concurrency limit.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        timeout: int = 240,
        debug: bool = False,
        rate_limit_delay: float = 0.0,
        seed: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        json_mode: bool = True,
        max_retries: int = 6,
    ):
        """
        Args:
            model: ARC model name, e.g. "gpt-oss-120b", "gpt-oss-120b-thinking-low",
                "GLM-5.3", "DeepSeek-V4.1-Flash". See the service documentation for the list.
            api_key: Personal ARC API key. If None, read from VT_ARC_API_KEY (or .env).
            base_url: API root. Defaults to VT_ARC_BASE_URL or https://llm-api.arc.vt.edu/api/v1.
            temperature: Default sampling temperature.
            max_tokens: Default maximum output tokens (reasoning included). Capped at 8,000.
            timeout: Request timeout in seconds. Fair-queued models (GLM-5.3) can wait up to
                9 minutes for a slot; raise this if you use one at a busy time.
            debug: If True, log all prompts and responses.
            rate_limit_delay: Seconds to wait before each request.
            seed: Optional sampling seed sent with every request.
            reasoning_effort: Optional override ("low"/"medium"/"high"/"max", model
                permitting). None leaves the model variant's own setting in force.
            json_mode: Ask for a JSON object via ``response_format`` in generate_json. If the
                gateway rejects the parameter it is dropped for the rest of the session.
            max_retries: Attempts per request for busy/unavailable responses and network errors.
        """
        self._model = model
        self._api_key = api_key or _read_api_key()
        self.base_url = (base_url or os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL).rstrip("/")
        self.default_temperature = temperature
        self.default_max_tokens = max_tokens
        self.timeout = timeout
        self.debug = debug
        self.rate_limit_delay = rate_limit_delay
        self.seed = seed
        self.reasoning_effort = reasoning_effort
        self.json_mode = json_mode
        self.max_retries = max_retries
        self.json_max_retries = 3
        # Usage accounting, for run manifests.
        self.n_calls = 0
        self.n_retries = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @classmethod
    def from_config(cls, config) -> "ARCBackend":
        """Create an ARCBackend from an LLMConfig.

        ``config.base_url`` and ``config.model`` are honoured only when they have been changed
        from LLMConfig's defaults, which are the local Ollama address and a local Ollama model
        name -- neither is valid for ARC.
        """
        base_url = config.base_url if config.base_url != _OLLAMA_DEFAULT_URL else None
        model = config.model
        if model == type(config)().model:
            # Still LLMConfig's default, a local Ollama model name that ARC does not serve.
            logger.warning(f"llm.model is the Ollama default ({model!r}); using {DEFAULT_MODEL!r} "
                           "for ARC. Set llm.model to choose an ARC model explicitly.")
            model = DEFAULT_MODEL
        return cls(
            model=model,
            api_key=config.api_key,
            base_url=base_url,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            timeout=config.timeout,
            debug=config.debug,
            rate_limit_delay=config.rate_limit_delay,
            seed=getattr(config, "seed", None),
        )

    @property
    def model_name(self) -> str:
        return self._model

    def _options(self, temperature: Optional[float], max_tokens: Optional[int]) -> dict:
        """The sampling options actually sent (also read by provenance.LLMCallRecorder)."""
        requested = max_tokens if max_tokens is not None else self.default_max_tokens
        opts = {
            "temperature": temperature if temperature is not None else self.default_temperature,
            "max_tokens": min(requested, MAX_NON_STREAMING_TOKENS),
        }
        if self.seed is not None:
            opts["seed"] = self.seed
        if self.reasoning_effort:
            opts["reasoning_effort"] = self.reasoning_effort
        return opts

    def _build_payload(self, prompt: str, system: Optional[str], temperature: Optional[float],
                       max_tokens: Optional[int], json_mode: bool) -> dict:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {"model": self._model, "messages": messages, "stream": False,
                   **self._options(temperature, max_tokens)}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _post(self, payload: dict) -> str:
        """POST a chat-completions payload, retrying busy responses; returns the content."""
        import requests

        if not self._api_key:
            raise ARCError(401, f"no API key: set {API_KEY_ENV} (or add it to .env)")
        if self.rate_limit_delay:
            time.sleep(self.rate_limit_delay)

        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries):
            final = attempt == self.max_retries - 1
            try:
                r = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
            except requests.RequestException as e:  # timeout / connection reset
                last_err = e
                if final:
                    raise
                self.n_retries += 1
                time.sleep(min(5.0 * (attempt + 1), 30.0))
                continue

            if r.status_code == 200:
                data = r.json()
                usage = data.get("usage") or {}
                self.n_calls += 1
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)
                choices = data.get("choices") or []
                if not choices:
                    raise ARCError(200, f"response has no choices: {str(data)[:200]}")
                return (choices[0].get("message") or {}).get("content") or ""

            err = _error_from(r)
            last_err = err
            if r.status_code not in _RETRY_WAIT_S or final:
                # 400/401/413 and the like: the request itself is wrong, retrying won't help.
                raise err
            wait = _retry_wait(r, attempt)
            logger.warning(f"{err}; retrying in {wait:.0f}s "
                           f"(attempt {attempt + 1}/{self.max_retries})")
            self.n_retries += 1
            time.sleep(wait)

        raise last_err  # pragma: no cover

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> str:
        payload = self._build_payload(prompt, system, temperature, max_tokens,
                                      json_mode=json_mode and self.json_mode)
        if self.debug:
            logger.debug(f"ARC SYSTEM:\n{system}\nARC PROMPT:\n{prompt}")
        try:
            content = self._post(payload)
        except ARCError as e:
            # Some gateway/model combinations do not accept response_format. Drop it once,
            # for the rest of this session, rather than fail every structured call.
            if e.status == 400 and "response_format" in payload:
                logger.warning(f"{e}; retrying without response_format and disabling json_mode")
                self.json_mode = False
                content = self._post(
                    {k: v for k, v in payload.items() if k != "response_format"})
            else:
                raise
        response = _THINK_RE.sub("", content).strip()
        if self.debug:
            logger.debug(f"ARC RESPONSE:\n{response}")
        return response

    def generate_json(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> dict:
        json_system = system or ""
        if json_system:
            json_system += "\n\n"
        json_system += "You must respond with valid JSON only. No additional text or explanation."

        # Goes through self.generate so an attached LLMCallRecorder sees every attempt.
        last_err: Optional[Exception] = None
        sys_prompt = json_system
        for attempt in range(self.json_max_retries):
            response = self.generate(prompt=prompt, system=sys_prompt, temperature=temperature,
                                     max_tokens=max_tokens, json_mode=True)
            try:
                return self._parse_json_response(response)
            except ValueError as e:
                last_err = e
                if self.debug:
                    logger.warning(f"generate_json parse failure (attempt {attempt + 1}/"
                                   f"{self.json_max_retries}); retrying")
                sys_prompt = (json_system + "\n\nCRITICAL: Output ONLY a single valid JSON "
                              "value. Do NOT include markdown code fences, <think> reasoning, "
                              "or any prose before or after the JSON.")
        raise last_err  # exhausted retries

    def _parse_json_response(self, response: str) -> dict:
        """Extract a JSON value from a model response (strips reasoning and code fences)."""
        response = _THINK_RE.sub("", response).strip()
        if not response:
            # Typically the whole max_tokens budget went to reasoning.
            raise ValueError("Could not parse JSON from response: empty content")
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass
        for pattern in (r"```json\s*([\s\S]*?)\s*```", r"```\s*([\s\S]*?)\s*```", r"(\{[\s\S]*\})"):
            m = re.search(pattern, response)
            if m:
                try:
                    return json.loads(m.group(1))
                except json.JSONDecodeError:
                    continue
        raise ValueError(f"Could not parse JSON from response: {response[:200]}")

    def is_available(self) -> bool:
        """True if a key is configured and the service accepts it."""
        if not self._api_key:
            return False
        try:
            import requests

            r = requests.get(f"{self.base_url}/models",
                             headers={"Authorization": f"Bearer {self._api_key}"}, timeout=15)
            return r.status_code == 200
        except Exception:  # noqa: BLE001
            return False

    def list_models(self) -> list[str]:
        """Names of the models this key can use."""
        import requests

        r = requests.get(f"{self.base_url}/models",
                         headers={"Authorization": f"Bearer {self._api_key}"}, timeout=15)
        if r.status_code != 200:
            raise _error_from(r)
        return [m.get("id") for m in (r.json().get("data") or []) if m.get("id")]

    def get_stats(self) -> dict:
        """Usage stats for provenance manifests. The key is never included."""
        return {
            "base_url": self.base_url,
            "n_calls": self.n_calls,
            "n_retries": self.n_retries,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_effort": self.reasoning_effort,
            "json_mode": self.json_mode,
        }


def _read_api_key() -> Optional[str]:
    """The key from the environment, falling back to a .env file in the working directory."""
    key = os.environ.get(API_KEY_ENV)
    if not key:
        from pygatos.utils import load_env_file

        load_env_file()
        key = os.environ.get(API_KEY_ENV)
    return key or None


def _error_body(response) -> dict:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _error_from(response) -> ARCError:
    """Build an ARCError from either error shape the service uses:
    ``{"error": {"code"|"reason": ..., "message": ...}}`` or Open WebUI's ``{"detail": ...}``."""
    body = _error_body(response)
    error = body.get("error")
    if isinstance(error, dict):
        code = error.get("code") or error.get("reason")
        message = error.get("message") or str(error)
    else:
        code = None
        message = error or body.get("detail") or (response.text or "")[:200]
    return ARCError(response.status_code, str(message)[:300], str(code) if code else None)


def _retry_wait(response, attempt: int) -> float:
    """Seconds to wait before retrying: the service's own figure when it gives one (in the
    error body or a Retry-After header), otherwise a per-status default that grows a little."""
    error = _error_body(response).get("error")
    candidates = [
        error.get("retry_after_s") if isinstance(error, dict) else None,
        response.headers.get("Retry-After"),
    ]
    for value in candidates:
        try:
            if value is not None:
                return max(1.0, min(float(value), 120.0))
        except (TypeError, ValueError):
            continue
    return min(_RETRY_WAIT_S[response.status_code] * (1 + 0.5 * attempt), 120.0)
