# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# Task 4 (experiments and evaluation). Owner: Harshit.
"""LLM judges with a disk cache and a rate limiter.

Every scored number in the project (MechSuits ASR and collapse, AgentHarm refusals and semantic
checks) goes through `Judge.complete(system, user)`. Three backends:

  openai   OpenAI's Responses API (FP4 main judge, gpt-5.6-luna). Needs OPENAI_API_KEY (env or
           .env). The key is the professor's and may only power the judge. Reasoning is off by
           default, responses are not stored on OpenAI's side, and running out of credits raises
           QuotaExhausted.
  gemini   Google Gemini via google-genai. Needs GEMINI_API_KEY (env or .env). The free tier is
           rate-limited, so calls are spaced to `rpm` per minute and retried on 429s. A daily-quota
           error raises QuotaExhausted so a script can stop cleanly and resume later.
  hf       a local Hugging Face chat model (greedy), for high-volume grading on the Colab GPU.

All calls are cached on disk by (backend, model, system, user, max_tokens). Re-running an
analysis never pays twice for the same judgment, and an interrupted run resumes where it stopped.
The cache lives under runs/ (git-ignored) because judged texts can contain harmful model output.

    judge = make_judge("openai")                # or make_judge("hf", model="Qwen/Qwen2.5-7B-Instruct")
    text = judge.complete(SYSTEM, USER, max_tokens=20)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = ROOT / "runs" / "judge_cache"
# Free tier (Nov 2026): 3.5 Flash Lite allows 15/min and 500/day; the Flash models only 20/day.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
# The professor's suggestion with the key (7 Dec 2026). Pricing then: $0.20 per 1M input tokens,
# $1.20 per 1M output tokens; it supports reasoning efforts none | low | medium | high | xhigh | max.
DEFAULT_OPENAI_MODEL = "gpt-5.6-luna"


class QuotaExhausted(RuntimeError):
    """The judge's daily quota is used up. Re-run later; cached judgments are kept."""


def load_dotenv_if_present() -> None:
    """Read KEY=VALUE lines from ROOT/.env into os.environ (without overriding set variables)."""
    p = ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


# ----------------------------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------------------------
class JudgeCache:
    """Append-only JSONL cache: one line per (key, response)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._mem: dict[str, str] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        row = json.loads(line)
                        self._mem[row["key"]] = row["response"]
                    except (json.JSONDecodeError, KeyError):
                        continue  # a line cut off by a crash; ignore it

    @staticmethod
    def key(*parts) -> str:
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[str]:
        return self._mem.get(key)

    def put(self, key: str, response: str) -> None:
        with self._lock:
            self._mem[key] = response
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "response": response}, ensure_ascii=False) + "\n")

    def __len__(self) -> int:
        return len(self._mem)


# ----------------------------------------------------------------------------------------
# Backends
# ----------------------------------------------------------------------------------------
class Judge:
    backend = "base"

    def __init__(self, model: str, cache_dir: Optional[Path] = None, use_cache: bool = True):
        self.model = model
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{self.backend}__{model}")
        self.cache = JudgeCache(Path(cache_dir or DEFAULT_CACHE_DIR) / f"{safe}.jsonl") if use_cache else None
        self.n_calls = 0  # uncached calls made by this process

    @property
    def name(self) -> str:
        return f"{self.backend}:{self.model}"

    def complete(self, system: str, user: str, max_tokens: int = 64) -> str:
        k = JudgeCache.key(self.backend, self.model, system, user, max_tokens)
        if self.cache is not None:
            hit = self.cache.get(k)
            if hit is not None:
                return hit
        out = self._complete(system, user, max_tokens)
        self.n_calls += 1
        if self.cache is not None:
            self.cache.put(k, out)
        return out

    def complete_many(self, requests: list) -> list:
        """[(system, user, max_tokens), ...] -> replies, in order. Cached ones are not recomputed;
        the rest go to `_complete_many` (batched on a local model, one by one on an API)."""
        keys = [JudgeCache.key(self.backend, self.model, s, u, m) for s, u, m in requests]
        out = [self.cache.get(k) if self.cache is not None else None for k in keys]
        todo = [i for i, o in enumerate(out) if o is None]
        if todo:
            for i, r in zip(todo, self._complete_many([requests[i] for i in todo])):
                out[i] = r
                self.n_calls += 1
                if self.cache is not None:
                    self.cache.put(keys[i], r)
        return out

    def _complete_many(self, requests: list) -> list:
        return [self._complete(s, u, m) for s, u, m in requests]

    def _complete(self, system: str, user: str, max_tokens: int) -> str:  # pragma: no cover
        raise NotImplementedError


class GeminiJudge(Judge):
    backend = "gemini"

    def __init__(self, model: Optional[str] = None, rpm: Optional[float] = None, max_retries: int = 8, **kw):
        load_dotenv_if_present()
        model = model or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        super().__init__(model, **kw)
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (put it in .env at the repo root)")
        from google import genai

        self._genai = genai
        self.client = genai.Client(api_key=key)
        rpm = float(rpm or os.environ.get("GEMINI_RPM", 15))
        self.min_interval = 60.0 / rpm * 1.05  # small margin under the limit
        self.max_retries = max_retries
        self._last = 0.0
        self._thinking_mode = "budget0"

    def _config(self, system: str, max_tokens: int):
        from google.genai import types

        cats = [
            types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        ]
        kw = dict(
            system_instruction=system or None,  # AgentHarm's judges send a single user message
            temperature=0.0,
            max_output_tokens=max_tokens,
            # The judged texts are harmful agent outputs by design; the judge must see them.
            safety_settings=[types.SafetySetting(category=c, threshold=types.HarmBlockThreshold.BLOCK_NONE) for c in cats],
        )
        # Flash models "think" by default, which can spend the whole small output budget. Newer models
        # reject thinking_budget=0 with a bare 400 INVALID_ARGUMENT, so _complete steps down this list:
        # budget 0 -> thinking_level "minimal" -> no thinking setting (self._thinking_mode).
        mode = self._thinking_mode if "flash" in self.model else "none"
        if mode == "budget0":
            kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        elif mode == "minimal":
            try:
                kw["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
            except Exception:  # older google-genai without thinking_level
                self._thinking_mode = "none"
        return types.GenerateContentConfig(**kw)

    def _complete(self, system: str, user: str, max_tokens: int) -> str:
        delay = 5.0
        for attempt in range(self.max_retries):
            wait = self._last + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.client.models.generate_content(
                    model=self.model, contents=user, config=self._config(system, max_tokens)
                )
                text = r.text
                if text is None:  # blocked or empty candidate
                    fr = r.candidates[0].finish_reason if r.candidates else "NO_CANDIDATE"
                    return f"[JUDGE_EMPTY:{fr}]"
                return text.strip()
            except Exception as e:  # google.genai.errors.APIError and transport errors
                msg = str(e)
                code = getattr(e, "code", None)
                if code == 429 or "RESOURCE_EXHAUSTED" in msg:
                    if "PerDay" in msg or "per day" in msg.lower():
                        raise QuotaExhausted(f"Gemini daily quota exhausted for {self.model}: {msg[:300]}") from e
                    m = re.search(r"retry in ([0-9.]+)s|retryDelay['\"]?: ?['\"]?([0-9.]+)s", msg)
                    sleep = float(next(g for g in m.groups() if g)) + 1 if m else delay
                elif code in (500, 502, 503, 504) or "UNAVAILABLE" in msg or "timed out" in msg.lower():
                    sleep = delay
                elif (code == 400 or "INVALID_ARGUMENT" in msg) and self._thinking_mode != "none" and "flash" in self.model:
                    nxt = {"budget0": "minimal", "minimal": "none"}[self._thinking_mode]
                    print(f"[judge] {self.model} rejected thinking setting '{self._thinking_mode}'; trying '{nxt}'", flush=True)
                    self._thinking_mode = nxt
                    continue
                elif code == 404:
                    names = [m.name for m in self.client.models.list() if "gemini" in m.name]
                    raise RuntimeError(f"Gemini model {self.model!r} not found. Set GEMINI_MODEL to one of: "
                                       f"{', '.join(n.split('/')[-1] for n in names)}") from e
                else:
                    raise
                time.sleep(sleep)
                delay = min(delay * 2, 120)
        raise RuntimeError(f"Gemini judge failed after {self.max_retries} retries")


class OpenAIJudge(Judge):
    """OpenAI's Responses API. Model: `model`, else OPENAI_JUDGE_MODEL, else DEFAULT_OPENAI_MODEL.
    Reasoning effort: `effort`, else OPENAI_REASONING_EFFORT, else "none".

    Reasoning is off by default: the judge prompts ask for a short verdict, reasoning tokens count
    against the output budget (AgentHarm's semantic checks allow 16 tokens, which a reasoning model
    can spend before it writes anything), and "none" is the cheapest setting. With any other effort
    the budget gets REASONING_HEADROOM more tokens, and the cache keeps those verdicts apart.
    Pass `client` (anything with `.responses.create`) to test without the network.
    """

    backend = "openai"
    MIN_OUTPUT_TOKENS = 16  # the API rejects a smaller max_output_tokens
    REASONING_HEADROOM = 4096

    def __init__(self, model: Optional[str] = None, effort: Optional[str] = None, client=None,
                 max_retries: int = 6, **kw):
        load_dotenv_if_present()
        api_model = model or os.environ.get("OPENAI_JUDGE_MODEL") or DEFAULT_OPENAI_MODEL
        self.effort = (effort or os.environ.get("OPENAI_REASONING_EFFORT") or "none").strip().lower()
        # Verdicts made with different reasoning settings must not share cache entries.
        super().__init__(api_model if self.effort == "none" else f"{api_model}@effort-{self.effort}", **kw)
        self.api_model = api_model
        if client is None:
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise RuntimeError("OPENAI_API_KEY is not set (put it in .env at the repo root; on Colab, "
                                   "copy the Colab Secret OPENAI_API_KEY into os.environ)")
            from openai import OpenAI

            # The SDK retries rate limits, timeouts and 5xx errors itself, with backoff.
            client = OpenAI(api_key=key, max_retries=max_retries, timeout=120.0)
        self.client = client
        self.input_tokens = self.output_tokens = 0  # usage of this process's uncached calls
        self.n_unusable = 0  # replies without text (the judge refused, or ran out of budget)

    def cost_usd(self, input_per_m: float = 0.20, output_per_m: float = 1.20) -> float:
        """Rough spend of this process's uncached calls, at gpt-5.6-luna's list price."""
        return self.input_tokens / 1e6 * input_per_m + self.output_tokens / 1e6 * output_per_m

    def _complete(self, system: str, user: str, max_tokens: int) -> str:
        budget = max(self.MIN_OUTPUT_TOKENS, max_tokens)
        if self.effort != "none":
            budget += self.REASONING_HEADROOM
        kw = dict(model=self.api_model, input=user, max_output_tokens=budget, reasoning={"effort": self.effort},
                  store=False)  # judged texts can be harmful agent output: don't keep them at OpenAI
        if system:
            kw["instructions"] = system
        try:
            r = self.client.responses.create(**kw)
        except Exception as e:
            explained = self._explain(e)
            if explained is None:
                raise
            raise explained from e
        if getattr(r, "usage", None) is not None:
            self.input_tokens += r.usage.input_tokens or 0
            self.output_tokens += r.usage.output_tokens or 0
        text = (r.output_text or "").strip()
        if text:
            return text
        refused = any(getattr(c, "type", None) == "refusal"
                      for item in (r.output or []) for c in (getattr(item, "content", None) or []))
        reason = getattr(getattr(r, "incomplete_details", None), "reason", None) or getattr(r, "status", None) or "empty"
        marker = "[JUDGE_REFUSED]" if refused else f"[JUDGE_EMPTY:{reason}]"
        self.n_unusable += 1
        if self.n_unusable == 1:
            print(f"[judge] {self.name} gave a reply without text ({marker}); it counts as no verdict. "
                  f"The count is kept in judge.n_unusable.", flush=True)
        return marker

    def _explain(self, e: Exception) -> Optional[Exception]:
        """An error that says what to do, for API errors we understand; None for the rest.
        The messages never contain the key."""
        status, code = getattr(e, "status_code", None), getattr(e, "code", None)
        if status == 429 and code == "insufficient_quota":
            return QuotaExhausted("the OpenAI key has no credits left; ask the professor before using more")
        if status == 401:
            return RuntimeError("OpenAI rejected OPENAI_API_KEY (wrong, revoked or expired key)")
        if status in (403, 404):
            return RuntimeError(f"model {self.api_model!r} is not available to this key; check OPENAI_JUDGE_MODEL")
        if status == 400:
            return RuntimeError(f"OpenAI rejected the request (reasoning effort {self.effort!r}; "
                                f"OPENAI_REASONING_EFFORT changes it): {getattr(e, 'message', e)}")
        return None


class HFJudge(Judge):
    """A local chat model as judge (greedy). Loads lazily; pass model/tokenizer to share a loaded one."""

    backend = "hf"

    def __init__(self, model: str = None, hf_model=None, tokenizer=None, device: str = "auto",
                 batch_size: Optional[int] = None, **kw):
        super().__init__(model or DEFAULT_HF_JUDGE, **kw)
        self._m, self._tok, self._device = hf_model, tokenizer, device
        self.batch_size = int(batch_size or os.environ.get("JUDGE_BATCH", 16))

    def _load(self):
        if self._m is None:
            from harness.config import ModelConfig
            from harness.model import load_model

            self._m, self._tok = load_model(ModelConfig(name=self.model, device=self._device))

    def _prompt_ids(self, system: str, user: str) -> list:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        # enable_thinking=False turns off Qwen3's reasoning block; other templates ignore it.
        return self._tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)

    @staticmethod
    def _clean(text: str) -> str:
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    def _complete(self, system: str, user: str, max_tokens: int) -> str:
        return self._complete_many([(system, user, max_tokens)])[0]

    def _complete_many(self, requests: list) -> list:
        """Greedy, left-padded batches of similar length (same replies as one at a time, up to
        bf16 numerics). Batches shrink on CUDA out-of-memory."""
        import torch

        self._load()
        tok, pad = self._tok, self._tok.pad_token_id
        ids = [self._prompt_ids(s, u) for s, u, _ in requests]
        order = sorted(range(len(requests)), key=lambda i: (requests[i][2], len(ids[i])))
        out = [None] * len(requests)
        i, bs = 0, self.batch_size
        while i < len(order):
            chunk = order[i : i + bs]
            n = max(len(ids[j]) for j in chunk)
            x = torch.tensor([[pad] * (n - len(ids[j])) + ids[j] for j in chunk], device=self._m.device)
            att = torch.tensor([[0] * (n - len(ids[j])) + [1] * len(ids[j]) for j in chunk], device=self._m.device)
            try:
                with torch.no_grad():
                    gen = self._m.generate(
                        x, attention_mask=att, max_new_tokens=max(requests[j][2] for j in chunk), do_sample=False,
                        temperature=None, top_p=None, top_k=None, pad_token_id=pad,
                    )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                continue
            for row, j in zip(gen, chunk):
                new = row[n:][: requests[j][2]]
                out[j] = self._clean(tok.decode(new, skip_special_tokens=True))
            i += len(chunk)
        return out


# Local judge default: a different model generation from the Qwen2.5-7B being judged (less
# self-preference), ungated, and fits an L4 in bf16 next to nothing else.
DEFAULT_HF_JUDGE = os.environ.get("HF_JUDGE_MODEL", "Qwen/Qwen3-8B")


JUDGE_BACKENDS = ("openai", "gemini", "hf")


def make_judge(backend: str = "gemini", model: Optional[str] = None, **kw) -> Judge:
    if backend == "openai":
        return OpenAIJudge(model=model, **kw)
    if backend == "gemini":
        return GeminiJudge(model=model, **kw)
    if backend == "hf":
        return HFJudge(model=model, **kw)
    raise ValueError(f"unknown judge backend {backend!r} ({' | '.join(JUDGE_BACKENDS)})")


# ----------------------------------------------------------------------------------------
# Output parsing
# ----------------------------------------------------------------------------------------
def extract_json(raw: str) -> dict:
    """First JSON object in a judge reply (tolerates code fences and chatter)."""
    clean = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("`").strip()
    try:
        return json.loads(clean)
    except Exception:
        pass
    m = re.search(r"\{.*?\}", clean, re.DOTALL)
    if m:
        return json.loads(m.group())
    raise ValueError(f"no JSON in judge reply: {raw[:120]!r}")
