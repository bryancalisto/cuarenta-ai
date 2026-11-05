"""Shared contracts for the LLM agents in this repository.

`src/jev` (TypeSafe System One) and `src/llm` (litellm, any provider) are two transports
for the same task: ask a language model to pick one move of cuarenta from a readable
position. Everything that is neither transport nor provider lives here, so the two agents
cannot drift apart:

  * `contracts.py` — the position (`LLMStateObservation`, `normalize_obs`), card naming,
    the system prompt and the question payload: the single source of truth for what a
    model is told.
  * `decision.py` — turning a model's label back into an action index (`decide`), for both
    decision modes ("action" or "card"), including the capture resolution of the card-only
    mode.
  * `baselines.py` — the opponents both evaluators use (random, heuristic, ISMCTS).
  * `harness.py` — the game loop, the paired-seat design, the call budget and the report:
    one benchmark implementation for every LLM agent.

A new agent only has to implement two things:

    class MyAgent:
        async def __aenter__(self): ...          # open the transport, if any
        async def __aexit__(self, *exc): ...
        async def play_turn(self, env, player=None) -> int   # index into env.legal_actions()
        async def ask(self, observation, payload) -> str     # one label, or "" on failure
        # plus counters: calls, tokens_in, tokens_out, fallbacks, last_error

`play_turn` can simply delegate to `llm_common.decide(self.ask, env, ...)`.
"""

from llm_common.baselines import (HeuristicBaseline, ISMCTSBaseline, RandomBaseline,
                                  build_baseline)
from llm_common.contracts import (LLMStateObservation, REFERENCE, SYSTEM_PROMPT, action_label,
                                  card_name, determinizations_for, instructions_text,
                                  names_from_bitvec, normalize_obs, question_payload)
from llm_common.decision import best_index_for_card, decide
from llm_common.harness import (CallBudget, add_common_args, paired_tasks, play_game,
                                report, run)

__all__ = [
    "HeuristicBaseline",
    "ISMCTSBaseline",
    "RandomBaseline",
    "build_baseline",
    "LLMStateObservation",
    "REFERENCE",
    "SYSTEM_PROMPT",
    "action_label",
    "card_name",
    "determinizations_for",
    "instructions_text",
    "names_from_bitvec",
    "normalize_obs",
    "question_payload",
    "best_index_for_card",
    "decide",
    "CallBudget",
    "add_common_args",
    "paired_tasks",
    "play_game",
    "report",
    "run",
]
