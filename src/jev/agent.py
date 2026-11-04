"""JevAgent: the "jev" System One model playing cuarenta, one decision per turn.

HOW A DECISION IS MADE
----------------------
1. Read the position from the env (`env.observe(player)` — the same observation dict the
   two neural pipelines use) and render it as `LLMStateObservation`: cards as text
   ("7 spades"), both cartones, the scores, whose turn it is.
2. Ask one `Choice` question whose criteria are the legal moves, so the model picks a
   move and the answer maps straight back to the index `env.step` takes.
3. Show a few DETERMINIZATIONS sampled with `src/ismcts/determinize.py` (the same sampler
   the ISMCTS search uses), labelled as *guesses* of the hidden hands: the information-set
   trick, reasoning over plausible worlds instead of one.
4. The play is greedy: the chosen label wins. When the answer is unusable (a label that is
   not one of the criteria, or no answer at all) the highest-probability criterion is
   used, and failing that a random legal move; `fallbacks` counts these and `last_error`
   says why.

`decision="card"` asks only which card to play (the criteria are the cards in hand) and
resolves the capture afterwards with the same scoring the heuristic bot uses. The default
`"action"` asks for the whole move, because what a play captures is part of the decision:
the env's legal actions are (card, capture set) pairs.

WHAT IS SENT
------------
`system_one(state=<system prompt>, questions={"move": Choice(...)})`:
  * `state` is the system prompt — identity, seat and team, the rules, and the card
    nomenclature;
  * the `Choice` carries the structured position (observation + determinizations), the
    question, and one criterion per legal move.

THE API KEY IS NOT HANDLED HERE
-------------------------------
`AsyncTypeSafeClient()` reads `TYPESAFE_API_KEY` from the environment (`TYPESAFE_BASE_URL`
and `TYPESAFE_DEFAULT_MODEL` are honoured the same way); `api_key`/`base_url` are forwarded
only when a caller passes them explicitly. One client serves a whole game:

    async with JevAgent() as agent:
        index = await agent.play_turn(env)      # index into env.legal_actions()

`model=None` leaves the SDK's default (`jev-latest`); `eval.py --model` overrides it. The
timeout is per HTTP call, and the SDK's default (10 s) is tight for a model that reasons,
so this agent asks for 30 s unless told otherwise.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import json

import numpy as np
from pydantic import BaseModel, Field
from typesafe_sdk import AsyncTypeSafeClient, Choice
from dotenv import load_dotenv

load_dotenv()

# The game core is the ISMCTS one: `eval.py` plays every baseline on that env, and its
# observation dict is the layout shared with `src/ppo/env.py: CuarentaEnv.observe`. The
# sibling directory goes on sys.path explicitly, the shim every self-contained pipeline
# uses (see src/rebel/network.py).
ISMCTS_DIR = Path(__file__).resolve().parent.parent / "ismcts"
if str(ISMCTS_DIR) not in sys.path:
    sys.path.insert(0, str(ISMCTS_DIR))

from card import ALL_RANKS, RANK_DISPLAY, Suit  # noqa: E402
from env import TEAMS  # noqa: E402

SUIT_NAMES: Dict[Suit, str] = {
    Suit.BRILLOS: "diamonds",
    Suit.CORAZONES_ROJOS: "hearts",
    Suit.CORAZONES_NEGROS: "spades",
    Suit.TREBOLES: "clubs",
}  # the suits' names as the rules text uses them, spelled out for a language model


def card_name(card) -> str:
    """Readable name of one card: "7 diamonds", "J spades"."""
    return f"{RANK_DISPLAY[card.rank]} {SUIT_NAMES[card.suit]}"


def names_from_bitvec(vec) -> List[str]:
    """
    Decode one 40-bit card vector from `env.observe` into card names.

    Bit `card.index` is set for every card in the set, and `card.index = suit * 10 + rank
    position` in every pipeline (see card.Card.index), so the inverse is a divmod.
    """
    names: List[str] = []
    for index in np.flatnonzero(np.asarray(vec).reshape(-1)):
        suit_number, rank_position = divmod(int(index), len(ALL_RANKS))
        names.append(f"{RANK_DISPLAY[ALL_RANKS[rank_position]]} {SUIT_NAMES[Suit(suit_number)]}")
    return names


class LLMStateObservation(BaseModel):
    """
    One position written for a language model: everything a player may legally know, the
    cards spelled out and the numbers kept as numbers.

    It is deliberately agent-agnostic — it mirrors `env.observe(player)` — so other
    LLM-based agents can share it: build it with `JevAgent.normalize_obs` and extend the
    prompt, not the model.
    """

    seat: int = Field(description="This player's seat, 0-3.")
    team: int = Field(description="The seat's team: 0 or 1 (seats 0+2 against 1+3).")
    teammate_seat: int = Field(description="The seat across the table, same team.")
    opponent_seats: List[int] = Field(description="The two seats of the other team.")
    hand: List[str] = Field(description="Cards in this seat's hand.")
    table: List[str] = Field(description="Cards face up on the table, in the order placed.")
    last_turn_set: Optional[str] = Field(
        default=None,
        description="The card placed on the previous turn, or null when the table was not "
                    "added to on that turn. Capturing it is a caida.",
    )  # None if there's no card in the table that was set on previous turn
    captured_cards: List[str] = Field(description="This team's carton: every card it captured.")
    captured_against: List[str] = Field(description="The opponent team's carton.")
    my_team_score: int = Field(description="This team's score in game points (first to 40 wins).")
    opp_team_score: int = Field(description="The opponent team's score.")
    deck_remaining: int = Field(description="Cards left in the face-down deck.")
    plays_this_deal: List[int] = Field(description="Cards each seat has played this deal, by seat.")
    legal_actions: List[str] = Field(
        default_factory=list,
        description="One label per legal move, in the env's order. The answer is exactly "
                    "one of these labels.",
    )


# ---------------------------------------------------------------------------
# Prompt text
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are Jev, an expert cuarenta player. You play to win the game, not to collect cards for
their own sake: points come from caidas, limpias and the carton, and the first team to 40
points wins.

You are sitting at seat {seat}, on team {team}. Your teammate is at seat {teammate}
(straight across the table); your opponents are at seats {opponents}. Seats alternate teams
around the table, so your teammate's cards are worth as much to you as your own.

THE GAME
- Four players in two teams, with a 40-card Spanish deck: ranks A, 2, 3, 4, 5, 6, 7, J, Q, K
  in four suits: diamonds, hearts, clubs and spades.
- Every seat is dealt 5 cards. On your turn you play exactly one card from your hand; when
  the hands run out the deck is dealt again.
- A played card either stays on the table, or captures table cards by one of:
  * the same rank (a 7 captures a 7);
  * two cards whose values add up to your card's value (a 7 captures a 4 and a 3). Only
    number cards can do this: J, Q and K capture only by rank or by a run, and neither they
    nor an A can be part of a sum;
  * a run of consecutive ranks: a 3 captures a 3, 4, 5, 6, J. The rank order is
    A, 2, 3, 4, 5, 6, 7, J, Q, K -- there is no 8, 9 or 10, so 7 is followed by J.
  When a capture is available with a card, that card MUST capture; it cannot be left on the
  table. If several captures are available you choose which one to take. Usually, bigger captures (with respect to amount of cards is preferable).
- CAIDA: capturing the card placed on the previous turn is worth 2 points.
- LIMPIA: a capture that takes every card on the table is worth 2 points, but only while
  your team is below 38 points.
- CARTON: when a deal ends each team counts the cards it captured. From 20 cards up you
  score cards - 19 + 5 points, rounded up to the next even number (19 cards score 0, 20
  score 6, 21 score 7 -> 8, 22 score 8, 23 score 9 -> 10). So, capturing the highest possible amount of cards is usually better.
- The first team to 40 points wins the game.

HOW TO READ THE POSITION
- "hand" is what you can play. "table" is what you can capture, in the order it was placed;
  "last_turn_set" is the card placed on the previous turn (the caida target).
- "captured_cards" is your team's carton and "captured_against" the opponents': those are
  the cards that score at the end of the deal, so taking cards is worth it even when the
  capture itself pays nothing.
- "determinizations" are GUESSES, not facts: sampled hands consistent with everything that
  has been played. Use them to weight odds, never as certain information.
"""


def _question_payload(observation: LLMStateObservation, determinizations: List[dict],
                      decision: str) -> dict:
    """The structured half of the question: the position, the guesses, and what to answer."""
    if decision == "card":
        return {
            "observation": observation.model_dump(),
            "determinizations": determinizations,
            "question": "It is your turn. Which card do you play?",
            "note": "Each criterion is one card in your hand. What it captures is resolved "
                    "by the rules afterwards.",
        }
    return {
        "observation": observation.model_dump(),
        "determinizations": determinizations,
        "question": "It is your turn. Which legal move do you play?",
        "note": "Each criterion is one legal move: the card you play, then what it captures "
                "('place on the table' when it captures nothing). A capture is mandatory "
                "whenever one is available.",
    }


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------

class JevAgent:
    """
    A cuarenta player backed by the "jev" model through TypeSafe System One.

    One instance is one player: it keeps the game's HTTP client, the counters a benchmark
    reports (calls, tokens, fallbacks) and its own RNG for determinizations. It is not
    thread-safe; `eval.py` drives it from one event loop.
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
    ) -> None:
        if decision not in ("action", "card"):
            raise ValueError(f"decision must be 'action' or 'card', got {decision!r}")
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.decision = decision
        self.n_determinizations = int(n_determinizations)
        self._rng = random.Random(rng_seed)
        self._client: Optional[AsyncTypeSafeClient] = None
        self._last_probabilities: Dict[str, float] = {}

        # Counters for the report; none of them affects a decision.
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0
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

    # ---- observation ------------------------------------------------------

    @staticmethod
    def normalize_obs(obs: dict, player: Optional[int] = None) -> LLMStateObservation:
        """
        Translate `env.observe(player)` into the readable `LLMStateObservation`.

        `player` defaults to the seat to move (the observation's `current_player`), which
        is the only seat whose legal actions the observation carries. The cartones are told
        apart by our team, not by who asked: `captured_cards` is always the asking seat's
        team, `captured_against` the other one.
        """
        seat = (int(np.asarray(obs["current_player"]).reshape(-1)[0])
                if player is None else int(player))
        team = TEAMS[seat]
        teammate = next(s for s in range(4) if s != seat and TEAMS[s] == team)
        opponents = [s for s in range(4) if TEAMS[s] != team]
        last_placed = names_from_bitvec(obs["last_placed"])

        return LLMStateObservation(
            seat=seat,
            team=team,
            teammate_seat=teammate,
            opponent_seats=opponents,
            hand=names_from_bitvec(obs["my_hand"]),
            table=names_from_bitvec(obs["table"]),
            last_turn_set=last_placed[0] if last_placed else None,
            captured_cards=names_from_bitvec(obs["my_team_captures"]),
            captured_against=names_from_bitvec(obs["opp_team_captures"]),
            my_team_score=int(np.asarray(obs["my_team_score"]).reshape(-1)[0]),
            opp_team_score=int(np.asarray(obs["opp_team_score"]).reshape(-1)[0]),
            deck_remaining=int(np.asarray(obs["deck_remaining"]).reshape(-1)[0]),
            plays_this_deal=[int(n) for n in np.asarray(obs["plays_this_deal"]).reshape(-1)],
        )

    # ---- prompting --------------------------------------------------------

    @staticmethod
    def _action_label(action) -> str:
        """One legal move as the model sees it: the card, then what it captures."""
        if action.capture:
            taken = ", ".join(card_name(c) for c in sorted(action.capture))
            return f"{card_name(action.card)} -> capture {taken}"
        return f"{card_name(action.card)} -> place on the table"

    def _determinizations(self, env, player: int) -> List[dict]:
        """
        Sample a few worlds consistent with everything played so far.

        Uses the ISMCTS determinizer, the reference sampler for this game: the root's hand,
        the table and both cartones are known, and the unseen cards are dealt into the
        other hands and the deck in proportion to how many cards each seat has played. The
        import is lazy because the module pulls in the rules and gymnasium.
        """
        if self.n_determinizations <= 0:
            return []
        from determinize import Determinizer

        determinizer = Determinizer(env, player)
        samples: List[dict] = []
        for _ in range(self.n_determinizations):
            sampled = determinizer.sample(self._rng)
            samples.append({
                "inferred_hands": {
                    f"seat {seat}": [card_name(c) for c in sampled.hands[seat]]
                    for seat in range(4) if seat != player
                },
                "inferred_deck": [card_name(c) for c in sampled.deck],
            })
        return samples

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
        state = env.state
        seat = int(state.current_player) if player is None else int(player)
        if seat != int(state.current_player):
            raise ValueError(f"seat {seat} is not to move (it is {state.current_player}'s turn)")

        legal = env.legal_actions()
        observation = self.normalize_obs(env.observe(seat), seat)
        determinizations = self._determinizations(env, seat)

        if self.decision == "card":
            # One criterion per distinct card in hand. The env's (card, capture) actions
            # are folded onto their card and the capture is resolved afterwards.
            labels: List[str] = []
            for card in state.hands[seat]:
                if card_name(card) not in labels:
                    labels.append(card_name(card))
            observation.legal_actions = labels
            payload = _question_payload(observation, determinizations, "card")
            choice = await self.ask(observation, payload)
            card = next((c for c in state.hands[seat] if card_name(c) == choice), None)
            if card is None:
                return self._rng.randrange(len(legal))
            return self._best_index_for_card(legal, state, card, seat)

        labels = [self._action_label(action) for action in legal]
        observation.legal_actions = labels
        payload = _question_payload(observation, determinizations, "action")
        choice = await self.ask(observation, payload)
        if choice in labels:
            return labels.index(choice)

        # Not a legal move: keep the game going on the most probable legal label and count
        # it, so a benchmark can report how often the model failed to answer in format.
        fallback = self._most_probable_label(labels)
        if fallback is not None:
            return labels.index(fallback)
        return self._rng.randrange(len(legal))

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
        system_prompt = SYSTEM_PROMPT.format(
            seat=observation.seat,
            team=observation.team,
            teammate=observation.teammate_seat,
            opponents=" and ".join(str(s) for s in observation.opponent_seats),
        )

        debug_payload = {
            "table": payload["observation"]["table"],
            "hand": payload["observation"]["hand"],
            "last-set": payload["observation"]["last_turn_set"] 
        }
        print('\n------ [QUESTIONS] ------\n')
        print(f'INSTRUCTIONS: {json.dumps(debug_payload, indent=4)}')
        # print(f'CRITERIA: {({label: None for label in labels})}')
        result = await client.system_one(
            state=system_prompt,
            questions={"move": Choice(instructions=payload,
                                      criteria={label: None for label in labels})},
        )
        self.calls += 1
        usage = getattr(result, "usage", None)
        if usage is not None:
            self.tokens_in += int(usage.input_tokens or 0)
            self.tokens_out += int(usage.output_tokens or 0)

        answer = result.choices.get("move")
        debug_ans = {
            "choice": answer.choice,
            "probs": answer.probabilities
        }
        print('\n[ANSWER]: ', json.dumps(debug_ans, indent=4), "\n")
        print('-' * 30, '\n')
        self._last_probabilities = dict(getattr(answer, "probabilities", None) or {})
        if answer is None or not answer.choice:
            self.fallbacks += 1
            self.last_error = "no choice in the response"
            self.last_choice = None
            return self._most_probable_label(labels) or (labels[0] if labels else "")

        self.last_choice = answer.choice
        if answer.choice in labels:
            return answer.choice

        # A label the model invented (renamed, translated, punctuated differently). The
        # probabilities over the criteria are still a usable ranking, so try them before
        # calling it a failure.
        self.fallbacks += 1
        self.last_error = f"answer {answer.choice!r} is not one of the criteria"
        fallback = self._most_probable_label(labels)
        return fallback if fallback is not None else answer.choice

    def _most_probable_label(self, labels: Sequence[str]) -> Optional[str]:
        """The highest-probability criterion among `labels`, if the last answer ranked them."""
        candidates = [(label, self._last_probabilities[label])
                      for label in labels if label in self._last_probabilities]
        return max(candidates, key=lambda pair: pair[1])[0] if candidates else None

    # ---- card-only mode ---------------------------------------------------

    @staticmethod
    def _best_index_for_card(legal: Sequence, state, card, seat: int) -> int:
        """
        Resolve a card-only answer into a full move.

        The capture is chosen with the same scoring the heuristic bot uses — a caida, then
        a limpia, then the capture that takes the most cards — so the ablation "the model
        picks the card, the rules pick the capture" is a decent baseline rather than "the
        first legal capture".
        """
        from captures import score_play
        from env import MAX_ACHIEVABLE_POINTS_BY_NON_CAIDA_ACTIONS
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
