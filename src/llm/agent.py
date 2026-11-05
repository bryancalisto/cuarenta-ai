"""LLMAgent: cuarenta through litellm, so any provider's model can be benchmarked.

This file is only the TRANSPORT: it renders one decision as a chat completion and parses the
answer back into a move. The position, the prompt and the mapping from an answer to an action
live in `src/llm_common`, shared with the System One agent in `src/jev`, so the two are
compared on the same words and the same decision logic.

WHY A CHAT CALL AND NOT A STRUCTURED PRIMITIVE
----------------------------------------------
System One answers a `Choice` with named criteria; a chat model has to be told the same
thing in text. `llm_common.contracts.instructions_text` renders the payload plus one line per
legal move and asks for `{"choice": "<label>"}`, and this agent parses that reply leniently:
JSON first, then the longest criterion that appears verbatim in the text. Anything else is a
formatting failure (`fallbacks`) and the shared decision logic plays a random legal move.

PROVIDER AND KEYS ARE THE USER'S SETUP
--------------------------------------
`model` is litellm's usual `provider/model` string (`openai/gpt-4o-mini`,
`anthropic/claude-sonnet-4-5`, `ollama/llama3.1`, ...). Credentials come from litellm's own
environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, ...); `api_key`/`api_base` are
forwarded only when a caller passes them explicitly, so nothing is stored here.

Usage:
    async with LLMAgent(model="openai/gpt-4o-mini") as agent:
        index = await agent.play_turn(env)      # index into env.legal_actions()
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from dotenv import load_dotenv

load_dotenv()

# Both the shared contracts and the game core are reached through the src/ shim: the same
# import works from anywhere, and `llm_common` owns the contracts for every LLM agent.
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm_common.contracts import (LLMStateObservation, REFERENCE,  # noqa: E402
                                  instructions_text, normalize_obs, system_prompt)
from llm_common.decision import decide, match_label  # noqa: E402

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _index_of(value, labels: Sequence[str]) -> Optional[str]:
    """The criterion a 1-based number names, or None when it is out of range/not a number."""
    try:
        index = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return labels[index - 1] if 1 <= index <= len(labels) else None


def _cache_written_tokens(usage) -> int:
    """Input tokens written INTO the cache this call (Anthropic reports them separately)."""
    for field in ("cache_creation_input_tokens",):
        value = getattr(usage, field, None)
        if value is None and isinstance(usage, dict):
            value = usage.get(field)
        if value:
            return int(value)
    details = getattr(usage, "prompt_tokens_details", None)
    if isinstance(details, dict):
        return int(details.get("cache_creation_input_tokens") or 0)
    return int(getattr(details, "cache_creation_input_tokens", 0) or 0)


def _cached_tokens(usage) -> int:
    """
    The cached part of the input tokens (`usage.prompt_tokens_details.cached_tokens`).

    Every provider reports it differently or not at all — litellm normalises the field but
    leaves it `None` when the provider does not send it — and some SDK versions hand usage
    back as a plain dict, so both shapes are accepted.
    """
    details = getattr(usage, "prompt_tokens_details", None)
    if details is None and isinstance(usage, dict):
        details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        return int(details.get("cached_tokens") or 0)
    return int(getattr(details, "cached_tokens", 0) or 0)
_OBJECT = re.compile(r"\{.*?\}", re.DOTALL)


class LLMAgent:
    """
    A cuarenta player backed by any litellm provider.

    One instance is one player: counters for the report, the sampling settings, and an RNG
    for determinizations. It is not thread-safe; the evaluators drive it from one event loop.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 300,
        timeout: float = 60.0,
        num_retries: int = 2,
        decision: str = "action",
        n_determinizations: int = 2,
        rng_seed: Optional[int] = None,
        json_mode: bool = False,
        drop_unsupported: bool = True,
        prompt_caching: str = "auto",
        parse_retries: int = 1,
        fallback_log: Optional[str] = None,
        name: Optional[str] = None,
        debug: bool = False,
    ) -> None:
        if decision not in ("action", "card"):
            raise ValueError(f"decision must be 'action' or 'card', got {decision!r}")
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.num_retries = num_retries
        self.decision = decision
        self.n_determinizations = int(n_determinizations)
        self.json_mode = json_mode
        self.drop_unsupported = drop_unsupported
        if prompt_caching not in ("auto", "on", "off"):
            raise ValueError(f"prompt_caching must be auto/on/off, got {prompt_caching!r}")
        self.prompt_caching = prompt_caching
        self.parse_retries = int(parse_retries)
        self.fallback_log = fallback_log
        self.name = name or model
        self.debug = debug
        self._rng = random.Random(rng_seed)
        self._litellm = None

        # Counters for the report; none of them affects a decision.
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.tokens_cached = 0
        self.tokens_cache_written = 0
        self.fallbacks = 0
        self.retries = 0
        self.last_error: Optional[str] = None
        self.last_choice: Optional[str] = None
        self.last_labels: List[str] = []

    # ---- client lifecycle -------------------------------------------------

    async def __aenter__(self) -> "LLMAgent":
        try:
            import litellm
        except ModuleNotFoundError as exc:            # a clear message beats an ImportError
            raise ModuleNotFoundError(
                "LLMAgent needs litellm: run `uv add litellm` (or `pip install litellm`)"
            ) from exc
        if self.drop_unsupported:
            # Providers reject parameters they do not support (o-series models and
            # temperature, for instance); litellm drops them per provider when asked.
            litellm.drop_params = True
        self._litellm = litellm
        return self

    async def __aexit__(self, *_exc) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        self._litellm = None

    # ---- the contracts, re-exported for this agent's users ---------------

    @staticmethod
    def normalize_obs(obs: dict, player: Optional[int] = None) -> LLMStateObservation:
        """`llm_common.contracts.normalize_obs`, kept on the class for symmetry with jev."""
        return normalize_obs(obs, player)

    # ---- the decision -----------------------------------------------------

    async def play_turn(self, env, player: Optional[int] = None) -> int:
        """Ask the model for this turn's move; return the index into `env.legal_actions()`."""
        return await decide(
            self.ask,
            env,
            decision=self.decision,
            n_determinizations=self.n_determinizations,
            rng=self._rng,
            player=player,
            stats=self,
        )

    async def ask(self, observation: LLMStateObservation, payload: dict) -> str:
        """
        One chat completion, plus at most `parse_retries` cheap follow-ups if the reply does
        not name a criterion.

        Returns the criterion label (or, as a last resort, the raw text, so the shared
        decision logic can still recognise a bare card name). A miss that survives the
        retries is counted in `fallbacks` and, if `fallback_log` is set, written out with
        the reply that caused it — that log is how the prompt gets fixed without guessing.
        """
        if self._litellm is None:
            raise RuntimeError("LLMAgent must be used as `async with LLMAgent(...) as agent:`")

        labels = observation.legal_actions
        self.last_labels = list(labels)
        messages = self._messages(observation, payload)
        if self.debug:
            print(f"\n------ [{self.model}] PROMPT ------\n{messages[1]['content']}\n")

        text = await self._complete(messages, self.max_tokens)
        label = self._parse_reply(text, labels)

        attempts = 0
        while label is None and attempts < self.parse_retries and labels:
            # One cheap retry beats one wasted turn: the second call only has to turn the
            # model's own answer into a number, and it carries the failed reply so the
            # model can see what it did.
            attempts += 1
            self.retries += 1
            retry_messages = messages + [
                {"role": "assistant", "content": text[:800]},
                {"role": "user", "content": self.RETRY_PROMPT},
            ]
            text = await self._complete(retry_messages, max_tokens=16)
            if self.debug:
                print(f"\n[{self.model}] RETRY REPLY: {text}\n" + "-" * 40 + "\n")
            label = self._parse_reply(text, labels)

        if label is not None:
            self.last_choice = label
            return label

        # Nothing usable. Keep the evidence (the log is how the prompt gets fixed) and hand
        # the raw text back: `decide` may still salvage a bare card name from it, and it is
        # `decide` that counts the failure — one count per turn played at random, not one
        # per unparsable reply.
        self.last_choice = None
        self.last_error = f"reply has no criterion: {text[:200]!r}"
        self._log_fallback(labels, text)
        return text

    RETRY_PROMPT = (
        "Your previous reply did not name one of the criteria. "
        'Reply with ONLY this JSON, nothing else: {"choice": <the number of the criterion '
        'you choose>}'
    )

    async def _complete(self, messages: list, max_tokens: int) -> str:
        """One request; updates the token counters and returns the reply text."""
        request = dict(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=max_tokens,
            timeout=self.timeout,
            num_retries=self.num_retries,
        )
        if self.api_key is not None:
            request["api_key"] = self.api_key
        if self.api_base is not None:
            request["api_base"] = self.api_base
        if self.json_mode:
            request["response_format"] = {"type": "json_object"}

        response = await self._litellm.acompletion(**request)
        self.calls += 1
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.tokens_in += int(getattr(usage, "prompt_tokens", 0) or 0)
            self.tokens_out += int(getattr(usage, "completion_tokens", 0) or 0)
            self.tokens_cached += _cached_tokens(usage)
            self.tokens_cache_written += _cache_written_tokens(usage)

        text = (response.choices[0].message.content or "").strip()
        if self.debug:
            print(f"\n[{self.model}] REPLY: {text}\n" + "-" * 40 + "\n")
        return text

    def _log_fallback(self, labels: Sequence[str], text: str) -> None:
        """Append the failing exchange to `fallback_log`, when one was requested."""
        if not self.fallback_log:
            return
        try:
            with open(self.fallback_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "model": self.model,
                    "labels": list(labels)[:64],
                    "reply": text[:2000],
                    "error": self.last_error,
                }, ensure_ascii=False) + "\n")
        except OSError as exc:                     # a log is not worth failing a game
            print(f"[LLMAgent] could not write fallback log: {exc}")

    def _uses_cache_breakpoints(self) -> bool:
        """
        Whether this provider needs an explicit `cache_control` marker.

        Anthropic only caches a prefix the request marks with `cache_control`; the OpenAI
        family caches automatically once the prefix is over ~1024 tokens, and a stray
        `cache_control` block would be rejected there. `--prompt-caching off` disables the
        marker everywhere, `on` forces it for a provider that accepts it.
        """
        if self.prompt_caching == "off":
            return False
        if self.prompt_caching == "on":
            return True
        model = (self.model or "").lower()
        provider = model.split("/", 1)[0]
        return provider == "anthropic" or "claude" in model

    def _messages(self, observation: LLMStateObservation, payload: dict) -> list:
        """
        The chat messages: a cacheable static prefix, then the one-turn question.

        Caching only ever covers a PREFIX, so everything that repeats is in front: the
        system prompt (identity, rules) plus `contracts.REFERENCE` (deck, scoring, strategy,
        answer format), which together are comfortably over both providers' minimum length.
        The variable part — the observation, the determinization samples and the criteria —
        comes last, where a cache miss is cheap.

        For Anthropic the end of the prefix is marked with `cache_control: ephemeral` (one
        breakpoint, refreshed every turn); the OpenAI family needs no marker, it caches the
        shared prefix by itself.
        """
        prefix = system_prompt(observation, name=self.name) + "\n\n" + REFERENCE
        question = instructions_text(observation, payload)
        if self._uses_cache_breakpoints():
            return [
                {"role": "system", "content": [
                    {"type": "text", "text": prefix,
                     "cache_control": {"type": "ephemeral"}},
                ]},
                {"role": "user", "content": question},
            ]
        return [
            {"role": "system", "content": prefix},
            {"role": "user", "content": question},
        ]

    @staticmethod
    def _parse_reply(text: str, labels: Sequence[str]) -> Optional[str]:
        """
        Recover the chosen criterion from a free-form reply, in order of specificity.

        1. The JSON the prompt asked for — whole text, a fenced block, or any `{...}` in it —
           with `choice`/`move`/`label`/`index`/`option`/`answer` as the key, holding either
           the criterion number or its label.
        2. A criterion quoted in prose (handled by `match_label`, which is lenient about
           case, punctuation, arrows and "of").
        3. A bare number: "3", "3.", "- 3", "option 3", "choice: 3" — the prompt asks for a
           number, so this is the common shape of a *correct* answer.
        Nothing else: a reply with no usable signal returns None and the caller counts a
        failure (after one cheap retry) rather than guessing.
        """
        if not text:
            return None

        candidates = [text]
        fenced = _FENCE.search(text)
        if fenced:
            candidates.append(fenced.group(1))
        candidates.extend(match.group(0) for match in _OBJECT.finditer(text))

        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(parsed, dict):
                continue
            for key in ("choice", "move", "label", "index", "option", "answer", "criterion"):
                value = parsed.get(key)
                if value is None or isinstance(value, bool):
                    continue
                label = _index_of(value, labels)          # a number: 1-based criterion
                if label is not None:
                    return label
                label = match_label(str(value), labels)    # a label, quoted or paraphrased
                if label is not None:
                    return label

        label = match_label(text, labels)
        if label is not None:
            return label

        for pattern in (r"(?:option|choice|criterion|answer)\s*[:#]?\s*(\d{1,2})\b",
                        r"^\s*[*#-]?\s*(\d{1,2})\s*[.)]?\s*$"):
            found = re.search(pattern, text, re.IGNORECASE)
            if found:
                label = _index_of(found.group(1), labels)
                if label is not None:
                    return label
        return None
