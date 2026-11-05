"""JevAgent: the "jev" System One model playing cuarenta, one decision per turn.

This file is only the TRANSPORT: a TypeSafe System One client that turns one decision into
one `Choice` question. The position, the prompt and the mapping from an answer back to a
move live in `src/llm_common`, shared with the litellm agent in `src/llm`, so the two are
compared on the same words and the same decision logic.

WHAT IS SENT
------------
`system_one(state=<system prompt>, questions={"move": Choice(...)})`:
  * `state` is the system prompt from `llm_common.contracts` — identity, seat and team,
    the rules, and the card nomenclature;
  * the `Choice` carries the structured position (observation + determinizations), the
    question, and one criterion per legal move.

`play_turn` delegates to `llm_common.decide`, which builds the position, asks `ask()`, and
maps the answer back to the index `env.step` takes (including the "card" decision mode,
where the capture is resolved by the rules).

THE API KEY IS NOT HANDLED HERE
-------------------------------
`AsyncTypeSafeClient()` reads `TYPESAFE_API_KEY` from the environment (`TYPESAFE_BASE_URL`
and `TYPESAFE_DEFAULT_MODEL` are honoured the same way); `api_key`/`base_url` are forwarded
only when a caller passes them explicitly. `load_dotenv()` runs at import so a `.env` file
works in development. One client serves a whole game:

    async with JevAgent() as agent:
        index = await agent.play_turn(env)      # index into env.legal_actions()

`model=None` leaves the SDK's default (`jev-latest`); `eval.py --model` overrides it. The
timeout is per HTTP call, and the SDK's default (10 s) is tight for a model that reasons,
so this agent asks for 30 s unless told otherwise.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from dotenv import load_dotenv
from typesafe_sdk import AsyncTypeSafeClient, Choice

load_dotenv()

# Both the shared contracts and the game core are reached through the src/ shim: the same
# import works from anywhere, and `llm_common` owns the contracts for every LLM agent.
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm_common.contracts import (LLMStateObservation, normalize_obs,  # noqa: E402
                                  system_prompt)
from llm_common.decision import decide  # noqa: E402


def _cached_tokens(response) -> int:
    """
    Cached input tokens, read from the raw response body.

    The SDK's `Usage` exposes only `input_tokens`/`output_tokens`, so a `cached_tokens`
    count (or `prompt_tokens_details`) that the server reports would be dropped on the way
    in; the raw HTTP body still has it, when the provider sends it at all.
    """
    try:
        body = response.raw_http_response.json()
    except Exception:                                  # no raw body, or not JSON: no count
        return 0
    details = ((body or {}).get("usage") or {}).get("prompt_tokens_details") or {}
    return int(details.get("cached_tokens") or 0)


class JevAgent:
    """
    A cuarenta player backed by the "jev" model through TypeSafe System One.

    One instance is one player: it keeps the game's HTTP client, the counters a benchmark
    reports (calls, tokens, fallbacks) and its own RNG for determinizations. It is not
    thread-safe; the evaluators drive it from one event loop.
    """

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 30.0,
        decision: str = "action",
        n_determinizations: int = 2,
        rng_seed: Optional[int] = None,
        debug: bool = True,
    ) -> None:
        if decision not in ("action", "card"):
            raise ValueError(f"decision must be 'action' or 'card', got {decision!r}")
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.decision = decision
        self.n_determinizations = int(n_determinizations)
        self.debug = debug
        self._rng = random.Random(rng_seed)
        self._client: Optional[AsyncTypeSafeClient] = None
        self._last_probabilities: Dict[str, float] = {}

        # Counters for the report; none of them affects a decision.
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.tokens_cached = 0
        self.fallbacks = 0
        self.last_error: Optional[str] = None
        self.last_choice: Optional[str] = None
        self.last_labels: List[str] = []

    # ---- client lifecycle -------------------------------------------------

    async def __aenter__(self) -> "JevAgent":
        await self._ensure_client()
        return self

    async def __aexit__(self, *_exc) -> None:
        await self.aclose()

    async def _ensure_client(self) -> AsyncTypeSafeClient:
        if self._client is None:
            self._client = AsyncTypeSafeClient(
                api_key=self.api_key,
                base_url=self.base_url,
                model=self.model,
                timeout=self.timeout,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # ---- the contracts, re-exported for this agent's users ---------------

    @staticmethod
    def normalize_obs(obs: dict, player: Optional[int] = None) -> LLMStateObservation:
        """`llm_common.contracts.normalize_obs`, kept on the class so old call sites work."""
        return normalize_obs(obs, player)

    # ---- the decision -----------------------------------------------------

    async def play_turn(self, env, player: Optional[int] = None) -> int:
        """
        The system prompt should contain:
        - Agent identity and general behavior instructive
        - Make clear what this player seat and team is in
        - Game rules
        - Nomenclature description (cards' rank and suits)


        "Choice" clause shoult contain:
        - Structured state:
            - Table cards
            - Carton cards
            - Determinizations infered from observable state obtained with existing determinizations function
        - Question: "Is this player's turn. What card should it play?"
        - Criteria:
            - Player available cards list
        """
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
        Send one question, keep the counters, and return the label the model chose.

        Public on purpose: another LLM agent only has to build its own `payload` (the
        question and, if it wants, a different rendering of `LLMStateObservation`) and
        reuse the transport, the counters and the fallback handling.
        """
        client = await self._ensure_client()
        labels = observation.legal_actions
        self.last_labels = list(labels)

        if self.debug:
            debug_payload = {
                "table": payload["observation"]["table"],
                "hand": payload["observation"]["hand"],
                "last-set": payload["observation"]["last_turn_set"],
            }
            print("\n------ [QUESTIONS] ------\n")
            print(f"INSTRUCTIONS: {json.dumps(debug_payload, indent=4)}")
            # print(f'CRITERIA: {({label: None for label in labels})}')

        result = await client.system_one(
            state=system_prompt(observation, name="Jev"),
            questions={"move": Choice(instructions=payload,
                                      criteria={label: None for label in labels})},
        )
        self.calls += 1
        usage = getattr(result, "usage", None)
        if usage is not None:
            self.tokens_in += int(usage.input_tokens or 0)
            self.tokens_out += int(usage.output_tokens or 0)
        self.tokens_cached += _cached_tokens(result)

        answer = result.choices.get("move")
        if self.debug:
            debug_ans = {
                "choice": getattr(answer, "choice", None),
                "probs": getattr(answer, "probabilities", None),
            }
            print("\n[ANSWER]: ", json.dumps(debug_ans, indent=4), "\n")
            print("-" * 30, "\n")

        self._last_probabilities = dict(getattr(answer, "probabilities", None) or {})
        if answer is None or not answer.choice:
            # `decide` counts the failure: it is the layer that knows whether the answer
            # ended up as a random move. Here we only record what went wrong.
            self.last_error = "no choice in the response"
            self.last_choice = None
            return self._most_probable_label(labels) or (labels[0] if labels else "")

        self.last_choice = answer.choice
        if answer.choice in labels:
            return answer.choice

        # A label the model invented (renamed, translated, punctuated differently). The
        # probabilities over the criteria are still a usable ranking, so try them before
        # handing it back; `decide` counts it if nothing usable comes out.
        self.last_error = f"answer {answer.choice!r} is not one of the criteria"
        fallback = self._most_probable_label(labels)
        return fallback if fallback is not None else answer.choice

    def _most_probable_label(self, labels: Sequence[str]) -> Optional[str]:
        """The highest-probability criterion among `labels`, if the last answer ranked them."""
        candidates = [(label, self._last_probabilities[label])
                      for label in labels if label in self._last_probabilities]
        return max(candidates, key=lambda pair: pair[1])[0] if candidates else None
