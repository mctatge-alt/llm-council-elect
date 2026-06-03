# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx>=0.27"]
# ///
"""
LLM Council — Karpathy workflow with role-conditioned OpenRouter advisors.

Stage 1: each advisor answers with its role system prompt.
Stage 2: anonymous peer review.
Stage 3: chairman synthesis (optional — slash commands use --no-chairman so the
in-editor coding agent is chairman).

Config: models.json next to this script (written by `aibench select --write`).
Install: cp council/council.py ~/.claude/council/council.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

_DEFAULT_MEMBERS = [
    {"role": "contrarian", "title": "The Contrarian", "model": "x-ai/grok-4.3",
     "system": "You are the Contrarian on an LLM Council. Find flaws and risks. Be direct."},
    {"role": "first_principles", "title": "The First Principles Thinker",
     "model": "anthropic/claude-sonnet-4.5",
     "system": "You are the First Principles Thinker. Strip assumptions and rebuild from basics."},
    {"role": "outsider", "title": "The Outsider", "model": "meta-llama/llama-4-maverick",
     "system": "You are the Outsider. No user context — only what is in the prompt."},
    {"role": "executor", "title": "The Executor", "model": "openai/gpt-5.1",
     "system": "You are the Executor. Focus on concrete next steps."},
]
_DEFAULT_CHAIRMAN_MODEL = "google/gemini-3.1-pro-preview"
_GENERIC_SYSTEM = (
    "You are an advisor on an LLM Council. Answer the user's question clearly and specifically."
)


@dataclass
class Member:
    role: str
    title: str
    model: str
    system: str

    @property
    def label(self) -> str:
        return f"{self.title} ({self.model})"


def _parse_member(raw: dict) -> Member | None:
    model = raw.get("model")
    if not model:
        return None
    return Member(
        role=raw.get("role") or "advisor",
        title=raw.get("title") or model,
        system=raw.get("system") or _GENERIC_SYSTEM,
        model=model,
    )


def load_council_config() -> tuple[list[Member], str | None]:
    """Read models.json (from aibench) or use built-in defaults."""
    cfg = Path(__file__).resolve().parent / "models.json"
    if cfg.exists():
        try:
            data = json.loads(cfg.read_text())
            if data.get("members"):
                members = [_parse_member(m) for m in data["members"]]
                members = [m for m in members if m is not None]
                if members:
                    chairman = data.get("chairman_model")
                    return members, chairman
            slugs = data.get("council_models") or []
            if slugs:
                return [
                    Member(role=f"advisor_{i+1}", title=f"Advisor {i+1}", model=s, system=_GENERIC_SYSTEM)
                    for i, s in enumerate(slugs)
                ], data.get("chairman_model")
        except (ValueError, OSError):
            pass
    return [_parse_member(m) for m in _DEFAULT_MEMBERS if _parse_member(m)], _DEFAULT_CHAIRMAN_MODEL


MEMBERS, CHAIRMAN_MODEL = load_council_config()

API_URL = "https://openrouter.ai/api/v1/chat/completions"
TIMEOUT = 180.0


def load_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        env_file = Path(__file__).resolve().parent / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                line = line.strip()
                if line.startswith("OPENROUTER_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not key:
        sys.exit(
            "ERROR: no OPENROUTER_API_KEY found.\n"
            "Set it in your environment or create a .env file next to this script:\n"
            "  OPENROUTER_API_KEY=sk-or-v1-...\n"
            "Get a key at https://openrouter.ai/"
        )
    return key


async def ask_model(client: httpx.AsyncClient, key: str, model: str, messages: list) -> str:
    try:
        resp = await client.post(
            API_URL,
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "messages": messages},
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except httpx.HTTPStatusError as e:
        return f"[ERROR from {model}: HTTP {e.response.status_code} — {e.response.text[:200]}]"
    except Exception as e:  # noqa: BLE001
        return f"[ERROR from {model}: {e}]"


async def stage1_first_opinions(
    client: httpx.AsyncClient, key: str, question: str, members: list[Member],
) -> dict[str, str]:
    async def one(m: Member) -> tuple[str, str]:
        messages = [
            {"role": "system", "content": m.system},
            {"role": "user", "content": question},
        ]
        return m.label, await ask_model(client, key, m.model, messages)

    pairs = await asyncio.gather(*[one(m) for m in members])
    return dict(pairs)


async def stage2_review(
    client: httpx.AsyncClient,
    key: str,
    question: str,
    opinions: dict[str, str],
    members: list[Member],
) -> dict[str, str]:
    labels = [chr(ord("A") + i) for i in range(len(opinions))]
    anon = "\n\n".join(
        f"### Response {label}\n{text}"
        for label, text in zip(labels, opinions.values())
    )
    review_prompt = (
        f"Original question:\n{question}\n\n"
        f"Below are anonymized responses from several assistants.\n{anon}\n\n"
        "Evaluate each response for accuracy and insight. Then rank them from best "
        "to worst by their letter, and briefly justify your ranking. Be critical and specific."
    )
    messages = [{"role": "user", "content": review_prompt}]
    tasks = [ask_model(client, key, m.model, messages) for m in members]
    results = await asyncio.gather(*tasks)
    return dict(zip([m.label for m in members], results))


async def stage3_chairman(
    client: httpx.AsyncClient,
    key: str,
    question: str,
    opinions: dict[str, str],
    reviews: dict[str, str] | None,
    chairman_model: str,
) -> str:
    parts = [f"Original question:\n{question}\n", "Council members' responses:"]
    for label, text in opinions.items():
        parts.append(f"\n--- {label} ---\n{text}")
    if reviews:
        parts.append("\nPeer reviews and rankings:")
        for label, text in reviews.items():
            parts.append(f"\n--- {label} ---\n{text}")
    parts.append(
        "\nAs Chairman of the council, synthesize the strongest, most accurate single "
        "answer to the original question. Resolve disagreements, keep what is correct and "
        "well-supported, and discard what is weak. Write the final answer directly to the user."
    )
    return await ask_model(
        client, key, chairman_model,
        [{"role": "user", "content": "\n".join(parts)}],
    )


async def run(question: str, quick: bool, chairman: bool) -> dict:
    key = load_api_key()
    members = MEMBERS
    chairman_model = CHAIRMAN_MODEL or _DEFAULT_CHAIRMAN_MODEL
    async with httpx.AsyncClient() as client:
        opinions = await stage1_first_opinions(client, key, question, members)
        reviews = None if quick else await stage2_review(client, key, question, opinions, members)
        final = (
            await stage3_chairman(client, key, question, opinions, reviews, chairman_model)
            if chairman and chairman_model
            else None
        )
    return {
        "question": question,
        "members": [{"role": m.role, "title": m.title, "model": m.model} for m in members],
        "opinions": opinions,
        "reviews": reviews,
        "final": final,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Query an LLM council via OpenRouter.")
    parser.add_argument("question", nargs="+", help="The question to ask the council.")
    parser.add_argument("--quick", action="store_true", help="Skip the peer-review stage.")
    parser.add_argument("--no-chairman", action="store_true",
                        help="Gather opinions + reviews only; in-editor agent synthesizes.")
    parser.add_argument("--json", action="store_true", help="Emit raw JSON.")
    args = parser.parse_args()

    question = " ".join(args.question)
    if not sys.stdin.isatty():
        extra = sys.stdin.read().strip()
        if extra:
            question = f"{question}\n\n--- Additional context ---\n{extra}"

    result = asyncio.run(run(question, args.quick, chairman=not args.no_chairman))

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("=" * 70)
    print("COUNCIL — INDIVIDUAL OPINIONS (role-conditioned)")
    print("=" * 70)
    for label, text in result["opinions"].items():
        print(f"\n{label}\n{'-' * 50}\n{text}\n")

    if result["reviews"]:
        print("=" * 70)
        print("COUNCIL — PEER REVIEWS & RANKINGS")
        print("=" * 70)
        for label, text in result["reviews"].items():
            print(f"\n{label}\n{'-' * 50}\n{text}\n")

    if result["final"] is not None:
        print("=" * 70)
        print(f"CHAIRMAN ({CHAIRMAN_MODEL}) — FINAL ANSWER")
        print("=" * 70)
        print(result["final"])
    else:
        print("=" * 70)
        print("COUNCIL GATHERING COMPLETE — CHAIRMAN SYNTHESIS PENDING")
        print("=" * 70)
        print("The calling agent (your in-editor model) should synthesize the final "
              "answer from the opinions and peer reviews above.")


if __name__ == "__main__":
    main()
