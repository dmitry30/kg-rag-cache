from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class BaseLLMClient(ABC):
    @abstractmethod
    def complete(self, prompt: str) -> str: ...


class LMStudioClient(BaseLLMClient):
    """Local LLM via LM Studio OpenAI-compatible API (http://localhost:1234/v1)."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:1234/v1",
        timeout: int = 900,
        enable_thinking: bool = False,
    ) -> None:
        self._model = model
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._timeout = timeout
        self._enable_thinking = enable_thinking
        # Ollama doesn't support LM Studio-specific fields
        self._lmstudio = "11434" not in base_url

    def complete(self, prompt: str) -> str:
        # /no_think disables Qwen3 reasoning mode in Ollama — faster and less conservative
        content = f"/no_think\n{prompt}" if not self._lmstudio else prompt
        payload: dict = {
            "model": self._model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": 4096,
        }
        if self._lmstudio:
            payload["cache_prompt"] = False
            if not self._enable_thinking:
                payload["thinking"] = {"type": "disabled"}
        payload_bytes = json.dumps(payload).encode()
        req = urllib.request.Request(
            self._url,
            data=payload_bytes,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            raise RuntimeError(f"LLM {e.code} → {self._url}\nBody: {body[:500]}") from e
        except Exception as e:
            raise RuntimeError(f"LLM request failed → {self._url} | {e}") from e
        content = data["choices"][0]["message"]["content"].strip()
        return _THINK_RE.sub("", content).strip()


class ClaudeCodeClient(BaseLLMClient):
    """Claude via `claude --print` CLI — no API key needed, uses Claude Code subscription."""

    def __init__(self, timeout: int = 120) -> None:
        if not shutil.which("claude"):
            raise RuntimeError("`claude` binary not found in PATH. Install Claude Code.")
        self._timeout = timeout

    def complete(self, prompt: str) -> str:
        cmd = ["cmd", "/c", "claude", "--print"] if os.name == "nt" else ["claude", "--print"]
        result = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=self._timeout,
            encoding="utf-8",
            cwd=Path.home(),
        )
        if result.returncode != 0:
            raise RuntimeError(f"claude CLI error: {result.stderr[:200]}")
        return result.stdout.strip()


class LoggingLLMClient(BaseLLMClient):
    """Wraps any LLM client and appends every prompt+response to a JSONL log file."""

    def __init__(self, inner: BaseLLMClient, log_path: Path) -> None:
        self._inner = inner
        self._log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)

    def complete(self, prompt: str) -> str:
        t0 = time.monotonic()
        response = self._inner.complete(prompt)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "elapsed_ms": elapsed_ms,
            "prompt": prompt,
            "response": response,
        }
        with self._log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return response


def build_llm_client(
    llm: str,
    model: str | None = None,
    base_url: str = "http://localhost:1234/v1",
    log_path: Path | None = None,
) -> BaseLLMClient:
    """Factory: build LLM client from CLI args.

    llm='local' → LMStudioClient (requires --model)
    llm='claude' → ClaudeCodeClient (requires claude CLI in PATH)
    """
    if llm == "local":
        if not model:
            raise ValueError("--model required when --llm local")
        client: BaseLLMClient = LMStudioClient(model=model, base_url=base_url)
    elif llm == "claude":
        client = ClaudeCodeClient()
    else:
        raise ValueError(f"Unknown --llm value: {llm!r}. Use 'local' or 'claude'.")

    if log_path is not None:
        return LoggingLLMClient(client, log_path)
    return client
