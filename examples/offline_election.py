"""Synthetic election only: no HTTP, credentials, paid calls or roster writes."""
import json
from dataclasses import asdict
from aibench.selection import select_council_by_roles

axes = ("correctness", "spec", "codeQuality", "efficiency", "stability", "refusal", "recovery")
candidates = [(vendor + "/synthetic-example", dict.fromkeys(axes, .5 + index / 20), vendor,
               {"composite": .5, "synthetic": True})
              for index, vendor in enumerate(("openai", "anthropic", "google", "example-vendor"))]
selection = select_council_by_roles(candidates)
print(json.dumps({"synthetic": True, "not_a_recommendation": True,
                  "members": [asdict(member) for member in selection.members]}, indent=2))
