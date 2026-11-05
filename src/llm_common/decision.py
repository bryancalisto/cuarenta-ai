"""Turning a model's answer back into a legal move.

The two LLM agents differ only in how they *send* the question; what happens around the
answer is the same, and lives here so both are benchmarked with the same decision logic:

  * build the position and the criteria for the current decision mode;
  * call the agent's `ask(observation, payload)` and map the returned label to an index;
  * in "card" mode, resolve which capture the rules should take for that card;
  * if the answer is not one of the criteria, fall back to a random legal move and let the
    caller count it (the caller passes `stats`, usually itself).

`ask` is expected to return a member of `observation.legal_actions`, or "" when the agent
could not recover any label from the reply.
"""

from __future__ import annotations

import random
from typing import Callable, Optional, Sequence

import re

from llm_common.contracts import (LLMStateObservation, action_label, card_name,
                                  determinizations_for, normalize_obs, question_payload)


def _normalize(text: str) -> str:
    """
    Lowercase, collapse whitespace, normalise the arrow and drop the words a model adds.

    Models rewrite a label in transit: "7 diamonds → capture 3 hearts" for "7 diamonds ->
    capture 3 hearts", "7 of diamonds" for "7 diamonds", a trailing period, smart dashes.
    Normalising those away is what lets the label comparison succeed without a second call.
    """
    text = (text or "").replace("→", "->").replace("⇒", "->").replace("—", "-").replace("–", "-")
    text = re.sub(r"\s+of\s+", " ", text)             # "7 of diamonds" == "7 diamonds"
    text = re.sub(r"\s+", " ", text).strip().strip('"\'`.,;:').lower()
    return text


def match_label(choice: str, labels: Sequence[str]) -> Optional[str]:
    """
    Map a free-form answer onto one of the criteria.

    Exact match first, then a punctuation/case-insensitive match, then the single label
    that contains the answer (or the answer that contains the label — models like to add
    "I choose ..."), preferring the longest. Returns None when nothing matches, which the
    caller turns into a formatting failure and a random legal move.
    """
    if choice in labels:
        return choice
    wanted = _normalize(choice)
    if not wanted:
        return None
    by_normal = {_normalize(label): label for label in labels}
    if wanted in by_normal:
        return by_normal[wanted]

    # Either direction: the answer may be a fragment of a label, or a sentence that quotes
    # one ("I choose K spades -> place on the table"). The longest match wins, because
    # "7 diamonds" is a prefix of both "7 diamonds -> place ..." and "7 diamonds -> capture".
    # A reply with no letters ("3", "2.") is a criterion NUMBER, not a label fragment: the
    # substring rule would otherwise match the "2" inside "2 clubs -> capture 2 spades".
    if not re.search(r"[a-z]", wanted):
        return None
    contained = [label for label in labels
                 if wanted in _normalize(label) or _normalize(label) in wanted]
    if contained:
        return max(contained, key=len)
    return None


def best_index_for_card(legal: Sequence, state, card, seat: int) -> int:
    """
    Resolve a card-only answer into a full move.

    The capture is chosen with the same scoring the heuristic bot uses — a caida, then a
    limpia, then the capture that takes the most cards — so the ablation "the model picks
    the card, the rules pick the capture" is a decent baseline rather than "the first legal
    capture".
    """
    from captures import score_play
    from env import MAX_ACHIEVABLE_POINTS_BY_NON_CAIDA_ACTIONS, TEAMS
    from utils import PointsReasons, has_reason

    options = [index for index, action in enumerate(legal) if action.card == card]
    if not options:
        return 0
    if len(options) == 1:
        return options[0]

    non_caida_allowed = state.scores[TEAMS[seat]] < MAX_ACHIEVABLE_POINTS_BY_NON_CAIDA_ACTIONS
    scored = []
    for index in options:
        action = legal[index]
        _points, reasons = score_play(
            played=action.card,
            capture_set=action.capture,
            table=state.table,
            last_placed=state.last_placed,
            non_caida_allowed=non_caida_allowed,
        )
        scored.append((
            index,
            has_reason(reasons, PointsReasons.CAIDA),
            has_reason(reasons, PointsReasons.LIMPIA),
            len(action.capture) if action.capture else 0,
        ))

    # Priority order, matching HeuristicAgent: caida, then limpia, then most cards.
    for wants_caida, wants_limpia in ((True, False), (False, True)):
        best = [row for row in scored if row[1] == wants_caida and row[2] == wants_limpia]
        if best:
            return max(best, key=lambda row: row[3])[0]
    return max(scored, key=lambda row: row[3])[0]


async def decide(
    ask: Callable,
    env,
    *,
    decision: str = "action",
    n_determinizations: int = 2,
    rng: Optional[random.Random] = None,
    player: Optional[int] = None,
    stats: Optional[object] = None,
) -> int:
    """
    One decision: build the position, ask `ask`, and return the index of the chosen move.

    `ask(observation, payload) -> str` must return one of `observation.legal_actions`, or
    "" when it has nothing usable. `rng` drives the determinization sampling and the
    last-resort random move; `stats` (the agent itself, normally) receives `.fallbacks` and
    `.last_error` when the answer is not a legal label.
    """
    rng = rng or random.Random()
    state = env.state
    seat = int(state.current_player) if player is None else int(player)
    if seat != int(state.current_player):
        raise ValueError(f"seat {seat} is not to move (it is {state.current_player}'s turn)")

    legal = env.legal_actions()
    observation = normalize_obs(env.observe(seat), seat)
    determinizations = determinizations_for(env, seat, n_determinizations, rng)
    payload = question_payload(observation, determinizations, decision)

    if decision == "card":
        # One criterion per distinct card in hand. The env's (card, capture) actions are
        # folded onto their card and the capture is resolved afterwards.
        labels = []
        for card in state.hands[seat]:
            if card_name(card) not in labels:
                labels.append(card_name(card))
        observation.legal_actions = labels
        choice = await ask(observation, payload)
        matched = match_label(choice, labels)
        card = next((c for c in state.hands[seat] if card_name(c) == matched), None)
        if card is None:
            _count_fallback(stats, f"answer {choice!r} is not a card in hand")
            return rng.randrange(len(legal))
        return best_index_for_card(legal, state, card, seat)

    labels = [action_label(action) for action in legal]
    observation.legal_actions = labels
    choice = await ask(observation, payload)
    matched = match_label(choice, labels)
    if matched is not None:
        return labels.index(matched)

    # The answer may still name the CARD and leave out the capture ("play the 7 clubs").
    # Resolving it with the rules is better than a random move, and it is what a human
    # reading the same answer would do.
    card = next((c for c in state.hands[seat] if card_name(c) in (choice or "")), None)
    if card is not None:
        return best_index_for_card(legal, state, card, seat)

    _count_fallback(stats, f"answer {choice!r} is not one of the criteria")
    return rng.randrange(len(legal))


def _count_fallback(stats: Optional[object], message: str) -> None:
    """Record a formatting failure on the caller, when it asked to be told."""
    if stats is None:
        return
    stats.fallbacks = getattr(stats, "fallbacks", 0) + 1
    stats.last_error = message
