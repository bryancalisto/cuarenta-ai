#!/usr/bin/env python3
"""
Benchmark an LLM agent (litellm, any provider) against the scripted baselines.

The benchmark itself — the game loop, the paired-seat design, the call budget, the report —
is `src/llm_common/harness.py`, shared with `src/jev/eval.py`, so the two transports are
measured identically and only the model changes between runs.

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
One chat completion per turn the agent's team owns, so a game is ~50-70 calls. `--max-calls`
stops the run instead of overspending; `--concurrency` overlaps games (one client each) once
you know the provider's rate limits.

Usage:
    uv run src/llm/eval.py --model openai/gpt-4o-mini --games 4
    uv run src/llm/eval.py --model anthropic/claude-sonnet-4-5 --games 8 --opponent random
    uv run src/llm/eval.py --model openai/gpt-4o-mini --games 8 --opponent ismcts \\
        --ismcts-checkpoint checkpoints-return/best_heuristic.pt --value-target return
    uv run src/llm/eval.py --model ollama/llama3.1 --games 4 --debug --max-calls 120

Model names are litellm's `provider/model` form; credentials come from the provider's own
environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OLLAMA_API_BASE`, ...).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

SRC_DIR = Path(__file__).resolve().parent.parent
# SRC_DIR first, so the script's own directory ends up in front: `agent`/`eval` are the
# local modules, `llm_common` and the game core are reached through the src shim.
for _path in (SRC_DIR, Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from agent import LLMAgent  # noqa: E402  (after the path shim: it reaches the game core)
from llm_common.harness import add_common_args, run  # noqa: E402


def make_agent(args):
    """One agent per game; the harness opens and closes it around the match."""
    def factory(seed: int) -> LLMAgent:
        return LLMAgent(
            model=args.model,
            api_key=args.api_key,
            api_base=args.api_base,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            num_retries=args.num_retries,
            decision=args.decision,
            n_determinizations=args.determinizations,
            rng_seed=seed,
            json_mode=args.json_mode,
            prompt_caching=args.prompt_caching,
            parse_retries=args.parse_retries,
            fallback_log=args.fallback_log,
            name=args.persona,
            debug=args.debug,
        )
    return factory


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark an LLM agent (litellm) against random / heuristic / ISMCTS.")
    add_common_args(parser)
    parser.add_argument("--model", type=str, required=True,
                        help="litellm model string, e.g. openai/gpt-4o-mini or "
                             "anthropic/claude-sonnet-4-5")
    parser.add_argument("--api-key", type=str, default=None,
                        help="forwarded as litellm's api_key (default: the provider's "
                             "environment variable, which is the recommended setup)")
    parser.add_argument("--api-base", type=str, default=None,
                        help="forwarded as litellm's api_base (for a self-hosted endpoint)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="sampling temperature (default 0, i.e. as deterministic as the "
                             "provider allows)")
    parser.add_argument("--max-tokens", type=int, default=300,
                        help="completion cap, so a chatty model cannot write an essay "
                             "(default 300)")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="seconds per request (default 60)")
    parser.add_argument("--num-retries", type=int, default=2,
                        help="litellm retries on transport errors (default 2)")
    parser.add_argument("--json-mode", action="store_true",
                        help="also ask the provider for JSON output "
                             "(response_format=json_object); the prompt already requests JSON, "
                             "so this is only needed for providers that enforce it")
    parser.add_argument("--prompt-caching", type=str, default="auto",
                        choices=["auto", "on", "off"],
                        help="'auto' marks the static prompt prefix for caching only where "
                             "the provider needs it (Anthropic); OpenAI caches by itself, so "
                             "no marker is sent there. 'off' sends plain strings")
    parser.add_argument("--parse-retries", type=int, default=1,
                        help="cheap follow-up calls allowed when a reply does not name a "
                             "criterion (default 1, the prompt asks for a number so this "
                             "should be rare); 0 disables them")
    parser.add_argument("--fallback-log", type=str, default=None,
                        help="append every unparsable reply to this JSONL file, with the "
                             "criteria it was choosing from — the evidence for fixing the "
                             "prompt instead of guessing why it failed")
    parser.add_argument("--persona", type=str, default=None,
                        help="name the model is given in the system prompt (default: the "
                             "model string)")
    parser.add_argument("--debug", action="store_true",
                        help="print each prompt and reply")
    args = parser.parse_args()

    run(args, make_agent(args), label="LLMAgent")


if __name__ == "__main__":
    main()
