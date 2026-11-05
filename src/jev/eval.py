#!/usr/bin/env python3
"""
Benchmark the JevAgent (TypeSafe System One, "jev" model) against the scripted baselines.

The benchmark itself — the game loop, the paired-seat design, the call budget, the report —
is `src/llm_common/harness.py`, shared with `src/llm/eval.py`, so the two transports are
measured identically. This file only adds the flags that are specific to System One.

THE OPPONENTS
-------------
  --opponent random     uniform random legal move: the floor.
  --opponent heuristic  the rule-based bot every other number here is measured against.
  --opponent ismcts     the trained CuarentaNet with its information-set search: the strong
                        baseline (and the bar the served engine clears).

SEATS AND THE PAIRED DESIGN
---------------------------
The agent plays a TEAM (seats 0+2 or 1+3); the other three seats are the baseline. Each deal
is played TWICE with the teams swapped, so the pair shares a shuffle and only the side
controls differ; the alternation also cancels the first-team edge.

COST
----
One model call per turn the agent's team owns, so a game is ~50-70 calls. `--max-calls`
stops the run instead of overspending; `--concurrency` overlaps games (one client each).

Usage:
    uv run src/jev/eval.py --games 4                       # vs the heuristic bot
    uv run src/jev/eval.py --games 8 --opponent random
    uv run src/jev/eval.py --games 8 --opponent ismcts \\
        --ismcts-checkpoint checkpoints-return/best_heuristic.pt --value-target return
    uv run src/jev/eval.py --games 4 --decision card --concurrency 2 --json jev.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent
# SRC_DIR first, so the script's own directory ends up in front: `agent`/`eval` are the
# local modules, `llm_common` and the game core are reached through the src shim.
for _path in (SRC_DIR, Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agent import JevAgent  # noqa: E402  (after the path shim: it reaches the game core)
from llm_common.harness import add_common_args, run  # noqa: E402


def make_agent(args):
    """One agent per game; the harness opens and closes it around the match."""
    def factory(seed: int) -> JevAgent:
        return JevAgent(
            model=args.model,
            timeout=args.timeout,
            decision=args.decision,
            n_determinizations=args.determinizations,
            rng_seed=seed,
            debug=args.debug,
        )
    return factory


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark the JevAgent (System One) against random / heuristic / ISMCTS.")
    add_common_args(parser)
    parser.add_argument("--model", type=str, default=None,
                        help="System One model name (default: the SDK's, i.e. "
                             "TYPESAFE_DEFAULT_MODEL or jev-latest)")
    parser.add_argument("--timeout", type=float, default=30.0,
                        help="seconds per model call (default 30)")
    parser.add_argument("--debug", action="store_true", default=True,
                        help="print each question and answer (default on)")
    parser.add_argument("--no-debug", dest="debug", action="store_false",
                        help="silence the per-move question/answer log")
    args = parser.parse_args()

    run(args, make_agent(args), label="JevAgent")


if __name__ == "__main__":
    main()
