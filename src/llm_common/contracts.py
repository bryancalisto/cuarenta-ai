"""The position as a language model sees it, and the words used to describe it.

This module is the single source of truth for what an LLM agent is told: both
`src/jev/agent.py` (TypeSafe System One) and `src/llm/agent.py` (litellm, any provider)
build their prompts from here, so a benchmark of one transport against the other compares
models, not prompts.

It mirrors `env.observe(player)` from `src/ismcts/env.py` (the layout shared with
`src/ppo/env.py`), with the cards spelled out and the rules written down once.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

# The game core is the ISMCTS one: the evaluators play every baseline on that env, and its
# observation dict is the shared layout. The directory goes on sys.path explicitly, the
# shim every self-contained pipeline in this repo uses.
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
    LLM-based agents can share it: build it with `normalize_obs` and extend the prompt, not
    the model.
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


def normalize_obs(obs: dict, player: Optional[int] = None) -> LLMStateObservation:
    """
    Translate `env.observe(player)` into the readable `LLMStateObservation`.

    `player` defaults to the seat to move (the observation's `current_player`), which is
    the only seat whose legal actions the observation carries. The cartones are told apart
    by our team, not by who asked: `captured_cards` is always the asking seat's team,
    `captured_against` the other one.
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


def action_label(action) -> str:
    """One legal move as the model sees it: the card, then what it captures."""
    if action.capture:
        taken = ", ".join(card_name(c) for c in sorted(action.capture))
        return f"{card_name(action.card)} -> capture {taken}"
    return f"{card_name(action.card)} -> place on the table"


# ---------------------------------------------------------------------------
# Prompt text
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are {name}, an expert cuarenta player. You play to win the game, not to collect cards for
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


# ---------------------------------------------------------------------------
# The static reference: a long, stable block of text that every turn shares
# ---------------------------------------------------------------------------
# Providers only cache a PROMPT PREFIX, and both the ones that matter here want it to be
# comfortably over a thousand tokens (OpenAI: >=1024; Anthropic: >=1024 for Sonnet/Opus,
# 2048 for Haiku). The rules in `SYSTEM_PROMPT` are not enough on their own, so this block —
# static reference material, identical on every turn of every game — is sent right after
# them and marked as a cache breakpoint (`llm/agent.py`). It is useful content, not padding:
# the value table, worked capture and carton examples, and the strategy checklist a player
# would want in front of them.
REFERENCE = """REFERENCE: THE DECK, THE SCORING AND THE ARITHMETIC

Card values. The deck has ten ranks, and only the number cards have a "value" usable in a
sum or a run:
  A  = 1       2 = 2      3 = 3      4 = 4      5 = 5
  6  = 6       7 = 7      J = 11     Q = 12     K = 13
Four suits: diamonds (brillos), hearts (corazones rojos), spades (corazones negros) and
clubs (treboles). Every rank appears once per suit, so each rank has four copies in play.

Capture arithmetic, spelled out with examples:
  - Same rank: a 5 captures any single 5 on the table (any suit).
  - Sum of two: a 7 captures a 4 and a 3; a 6 captures a 2 and a 4, or a 5 and an A; an 8
    does not exist, and neither does 9 or 10, so a 7 is the largest number card.
  - Runs (stairs): a 3 captures 3,4,5,6,J -- consecutive ranks in the order
    A,2,3,4,5,6,7,J,Q,K. A 7 captures 7,J; a J captures J,Q,K; a Q captures Q,K; a K
    captures only a K.
  - Figures and aces: J, Q, K and A never take part in a two-card sum. A J can only capture
    by rank or by a run; an A only by rank.
  - Chained captures: if one card can both start a run and make a two-card sum on the same
    table, the rules allow taking BOTH groups in one play (a 5 taking 2,3 by sum and 5,6,7
    by run). Check the offered criteria for that combined move before assuming it is not
    there.
  - Mandatory capture: when a card in hand can capture, playing it without capturing is
    not a legal move; that card must be used as a capture. Cards that cannot capture may be
    placed freely.

Scoring, with the exact arithmetic:
  - Every captured card goes to that team's carton: it is not worth points immediately, it
    counts at the end of the deal and it denies the opponent the card.
  - CAIDA = 2 points, when the capture takes the card that was placed on the previous turn
    (the "last_turn_set" field). Taking it is worth 2 points on top of the carton value.
  - LIMPIA = 2 points, when the capture takes EVERY card on the table. Only while your team
    is below 38 points. A limpia that clears a big table is usually the best available move.
  - CARTON at the end of a deal, per team: no points below 20 cards, then
       19 cards -> 0        20 -> 6        21 -> 7 -> 8        22 -> 8
       23 -> 9 -> 10        24 -> 10       25 -> 11 -> 12      26 -> 12
       27 -> 13 -> 14       28 -> 14       29 -> 15 -> 16      30 -> 16
    i.e. points = cards - 19 + 5, rounded UP to the next even number, and zero for a team at
    38 points or more. Twenty captured cards is the threshold that starts paying, so a team
    sitting on 19 cards is one card away from 6 points.
  - The first team to 40 points wins, so a deal of 8 points can decide the game.

STRATEGY CHECKLIST, IN PRIORITY ORDER
  1. A caida that is available is almost always the best move: 2 points now, and it usually
     takes a small capture anyway.
  2. A limpia that is available is the next best: 2 points and it denies the whole table.
     Below 38 points, clear the table if you can.
  3. Otherwise take the capture that collects the most cards, because the carton is where
     the bulk of the points live (a 20-card carton is 6 points, 26 cards is 12).
  4. When choosing between equal captures, prefer the one that leaves the table in a shape
     the opponents cannot exploit, and keep a card that answers the next caida.
  5. When you must place, do not place the value that equals the last card played if you
     can avoid it: that hands the next player a caida.
  6. Count. The "captured_cards" and "captured_against" lists give both cartons exactly, so
     you can see who is closer to the 20-card threshold and who will score at the end of the
     deal.
  7. Your teammate's captures are your captures: a card taken by seat 2 is in YOUR carton.

A DEAL, START TO FINISH
  - The deck is shuffled and every seat gets 5 cards; the remaining 20 stay face down.
  - Play goes around the table in seat order. Each turn one card leaves a hand; a deal lasts
    16 turns (4 hands of 5 for each seat is 20 cards, so a deal is 20 plays: 5 per seat).
  - When every hand is empty the next 5 cards per seat are dealt from the deck. When the deck
    cannot fill another round the deal ends and both cartons are counted.
  - So the shape of a deal is: four rounds of five turns per seat, then the carton.
  - Table cards never leave unless captured: a big table is both an opportunity (a limpia)
    and a risk (it is what the opponents will be taking).

WORKED EXAMPLE OF ONE TURN
  Position: your hand is 4 diamonds, 7 clubs, K hearts; the table is 3 spades, 4 hearts,
  5 diamonds; the last card placed on the previous turn was 5 diamonds; your team has 19
  cards in its carton.
  Legal options the env would offer:
      "4 diamonds -> capture 4 hearts"            (same rank, carton +1)
      "7 clubs -> capture 3 spades, 4 hearts"     (sum to 7, carton +2)
      "K hearts -> place on the table"            (cannot capture, so placing is legal)
  Reading it: the carton is at 19 cards, so one more card reaches the 20-card threshold
  (6 points) and the 7 clubs takes two cards at once. Neither capture is a caida (the last
  card was 5 diamonds, not 4 or 7) and neither clears the table, so the tie-break is card
  count: the 7 clubs capture is the move. That is the shape of most decisions: pay the
  2-point bonuses when available, otherwise take the most cards without breaking your table.

COMMON MISTAKES
  - Playing a card that can capture without capturing: the rules do not allow it, so such a
    move is never in the criteria. If a card appears only as a capture, that is why.
  - Forgetting that J, Q and K cannot be summed: a 7 cannot capture K+... by a two-card sum.
  - Forgetting the 40-point race: hoarding cards but losing the game is a loss. The score
    fields are the state of the race, not decoration.
  - Ignoring the teammate: cards your partner captures count for your team too, so leaving a
    card that your partner can take is often as good as taking it yourself.
  - Trusting a determinization sample: it is one plausible world among many. Out of three
    samples, the card that appears once is a guess; the one that appears three times is a
    strong inference.

ANSWER FORMAT
  Reply with one JSON object and nothing else, naming exactly one criterion:
      {"choice": "<the criterion label, copied verbatim>"}
  Labels look like "7 diamonds -> capture 3 hearts, 4 clubs" or "K spades -> place on the
  table". Copy the label you chose exactly; do not invent, shorten or translate it.
"""


def system_prompt(observation: LLMStateObservation, name: str = "Jev") -> str:
    """The system prompt for one decision: identity, seat/team, rules, nomenclature."""
    return SYSTEM_PROMPT.format(
        name=name,
        seat=observation.seat,
        team=observation.team,
        teammate=observation.teammate_seat,
        opponents=" and ".join(str(s) for s in observation.opponent_seats),
    )


def determinizations_for(env, player: int, n: int, rng) -> List[dict]:
    """
    Sample `n` worlds consistent with everything played so far.

    Uses the ISMCTS determinizer, the reference sampler for this game: the root's hand,
    the table and both cartones are known, and the unseen cards are dealt into the other
    hands and the deck in proportion to how many cards each seat has played. The import is
    lazy because the module pulls in the rules and gymnasium.
    """
    if n <= 0:
        return []
    from determinize import Determinizer

    determinizer = Determinizer(env, player)
    samples: List[dict] = []
    for _ in range(n):
        sampled = determinizer.sample(rng)
        samples.append({
            "inferred_hands": {
                f"seat {seat}": [card_name(c) for c in sampled.hands[seat]]
                for seat in range(4) if seat != player
            },
            "inferred_deck": [card_name(c) for c in sampled.deck],
        })
    return samples


def question_payload(observation: LLMStateObservation, determinizations: List[dict],
                     decision: str) -> dict:
    """
    The structured half of the question: the position, the guesses, and what to answer.

    `decision` is "action" (which legal move, the default) or "card" (which card; the
    capture is resolved by the rules afterwards).
    """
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


def instructions_text(observation: LLMStateObservation, payload: dict) -> str:
    """
    The chat-style rendering of one question, for providers without a criteria primitive.

    The criteria are NUMBERED and the answer format asks for the number, not the label:
    copying a 40-character label back verbatim is where a chat model most often fails (it
    reformats the arrows, drops a comma, truncates while explaining), and a one- or
    two-digit number cannot be mistyped in transit. The parser accepts either form, so a
    model that quotes the label anyway still works.
    """
    import json

    lines = "\n".join(f"{i}. {label}"
                      for i, label in enumerate(observation.legal_actions, start=1))
    return (
        f"{payload['question']}\n\n"
        f"{payload['note']}\n\n"
        f"Criteria (they are numbered; the table and your hand are described below):\n"
        f"{lines}\n\n"
        f"Position and guesses:\n{json.dumps(payload, ensure_ascii=False, indent=1)}\n\n"
        "Answer with ONE JSON object and nothing else, naming the NUMBER of the criterion "
        "you choose:\n"
        '    {"choice": <number>}\n'
        "Do not copy the label, explain, or name a card: just the number."
    )
