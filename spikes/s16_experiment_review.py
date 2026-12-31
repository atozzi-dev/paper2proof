"""S16 (A-74): can a model find the defects of an experiment script before it runs?

Sends the scripts of real runs, wrong and right, to several Token Factory models with the
reviewer's prompt and writes their answers for a human to compare with the known defects. The
cases hold paper text, so they are not in the repository.

    uv run python spikes/s16_experiment_review.py --cases <dir of *.json> --out <file> \
        --models <id> [<id> ...] --max-usd 0.45 --confirm-spend

It costs money: it stops sending once the tokens spent reach --max-usd.
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from app.models.prompt_files import load_prompt
from app.models.untrusted import UNTRUSTED_NOTICE, wrap_untrusted

BASE_URL = "https://api.tokenfactory.nebius.com/v1/"


def request(case: dict[str, Any]) -> str:
    """What the reviewer reads: the claims, their keys, the setup, the paper and the script."""
    smoke = case["smoke"]
    script = smoke["entrypoint"].removeprefix("workspace/")
    keys = json.dumps(smoke["measures"], indent=1)
    setup = json.dumps(case["plan"].get("setup", []), indent=1, ensure_ascii=False)
    files = "\n\n".join(
        f"# file: {name}{' (the one that runs)' if name == script else ''}\n{text}"
        for name, text in case["files"].items()
    )
    return "\n\n".join(
        [
            "Claims to test:",
            wrap_untrusted(json.dumps(case["claims"], indent=1), source="paper", max_chars=8000),
            "The metrics.json keys the script's author declared for each claim:",
            wrap_untrusted(keys, source="workspace", max_chars=4000),
            "Facts about the machine the script runs on:",
            wrap_untrusted("\n".join(case.get("facts", [])), source="run", max_chars=2000),
            "Setup listed from the paper:",
            wrap_untrusted(setup, source="plan", max_chars=4000),
            "The paper, the experiment sections first:",
            wrap_untrusted(case["excerpt"], source="paper", max_chars=16_000),
            "The script to review:",
            wrap_untrusted(files, source="workspace", max_chars=60_000),
        ]
    )


def findings(paths: list[Path]) -> dict[str, list[dict[str, Any]]]:
    """The `invalidates` findings of earlier rounds, by case, for the second look."""
    found: dict[str, list[dict[str, Any]]] = {}
    for path in paths:
        for row in json.loads(path.read_text(encoding="utf-8")):
            text = row.get("text") or ""
            try:
                defects = json.loads(text[text.index("{") : text.rindex("}") + 1])["defects"]
            except ValueError:
                continue
            for d in defects:
                if d["severity"] == "invalidates":
                    kept = {k: d[k] for k in ("claim_ids", "line", "problem")}
                    found.setdefault(row["case"], []).append(kept)
    return {
        case: [{"id": i, **d} for i, d in enumerate(rows, start=1)] for case, rows in found.items()
    }


class Budget:
    def __init__(self, max_usd: float, prices: dict[str, tuple[float, float]]) -> None:
        self.max_usd, self.prices, self.spent, self.held = max_usd, prices, 0.0, 0.0

    def hold(self, model: str, chars_in: int, max_out: int) -> float | None:
        """Set aside the most a call can cost (3 characters a token), or None if it won't fit."""
        price_in, price_out = self.prices[model]
        worst = (chars_in / 3 * price_in + max_out * price_out) / 1e6
        if self.spent + self.held + worst > self.max_usd:
            return None
        self.held += worst
        return worst

    def add(self, model: str, tokens_in: int, tokens_out: int) -> float:
        price_in, price_out = self.prices[model]
        cost = (tokens_in * price_in + tokens_out * price_out) / 1e6
        self.spent += cost
        return cost


async def prices(client: AsyncOpenAI) -> dict[str, tuple[float, float]]:
    """USD per million tokens, from the catalogue itself."""
    page = await client.models.list(extra_query={"verbose": "true"})
    found = {}
    for model in page.data:
        price = (model.model_extra or {}).get("pricing") or {}
        found[model.id] = (
            float(price.get("prompt") or 0) * 1e6,
            float(price.get("completion") or 0) * 1e6,
        )
    return found


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--max-usd", type=float, default=0.45)
    parser.add_argument("--max-output", type=int, default=16_000)
    parser.add_argument("--confirm", type=Path, nargs="*", help="check these rounds' findings")
    parser.add_argument("--effort", default="medium", help="reasoning effort of gpt-oss")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--confirm-spend", action="store_true")
    args = parser.parse_args()
    if not args.confirm_spend:
        print("this spends money: add --confirm-spend", file=sys.stderr)
        return 2
    client = AsyncOpenAI(
        base_url=BASE_URL, api_key=os.environ["NEBIUS_API_KEY"], timeout=300, max_retries=1
    )
    listed = await prices(client)
    missing = [m for m in args.models if listed.get(m, (0, 0))[1] <= 0]
    if missing:
        print(f"no price in the catalogue: {missing}", file=sys.stderr)
        return 2
    budget = Budget(args.max_usd, listed)
    system = load_prompt("reviewer_confirm" if args.confirm else "reviewer_experiment").render(
        untrusted_notice=UNTRUSTED_NOTICE
    )
    cases = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.cases.glob("*.json"))]
    listed_findings = findings(args.confirm or [])
    if args.confirm:
        cases = [c for c in cases if c["run"] in listed_findings]
    results: list[dict[str, Any]] = []
    slots = {m: asyncio.Semaphore(args.parallel) for m in args.models}

    async def one(model: str, case: dict[str, Any]) -> None:
        async with slots[model]:
            row: dict[str, Any] = {"model": model, "case": case["run"], "arxiv": case["arxiv"]}
            prompt = request(case)
            if args.confirm:
                rows = listed_findings[case["run"]]
                row["findings"] = rows
                prompt += "\n\nThe findings to check:\n" + wrap_untrusted(
                    json.dumps(rows, indent=1), source="reviewer", max_chars=20_000
                )
            held = budget.hold(model, len(system) + len(prompt), args.max_output)
            if held is None:
                results.append({**row, "error": "budget"})
                return
            start = time.monotonic()
            try:
                extra: dict[str, Any] = {}
                if "nvidia" in model:
                    extra = {"chat_template_kwargs": {"enable_thinking": True}}
                elif "gpt-oss" in model:
                    extra = {"reasoning_effort": args.effort}
                answer = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=args.max_output,
                    extra_body=extra,
                )
            except Exception as err:  # a spike: every failure is a result
                results.append({**row, "error": repr(err)[:300]})
                return
            finally:
                budget.held -= held
            usage = answer.usage
            tokens = (usage.prompt_tokens, usage.completion_tokens) if usage else (0, 0)
            results.append(
                {
                    **row,
                    "seconds": round(time.monotonic() - start, 1),
                    "tokens": tokens,
                    "usd": round(budget.add(model, *tokens), 5),
                    "finish": answer.choices[0].finish_reason,
                    "text": answer.choices[0].message.content,
                }
            )

    await asyncio.gather(*(one(m, c) for c in cases for m in args.models))
    args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    errors = sum("error" in r for r in results)
    print(f"{len(results)} reviews, {errors} errors, {budget.spent:.3f} USD -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
