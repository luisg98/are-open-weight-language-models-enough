"""AMALIA's position in five slices of the dated, two-header EuroEval table."""
import csv
import re
from pathlib import Path

from euroeval_european_gap import SOURCE, base_id

AMALIA = "amalia-llm/AMALIA-9B-0626-DPO"
LANGUAGES = ("English", "Portuguese")
SLICES = ("All", "Open", "At most 10B", "Instruct or reasoning at most 10B", "Non-reasoning instruct at most 10B")
PT_UNCERTAINTY = 0.07  # AMALIA's published Portuguese interval in the snapshot (2.31 ± 0.07)


def pools(path=SOURCE):
    scores = {label: {language: {} for language in LANGUAGES} for label in SLICES}
    with Path(path).open(encoding="utf-8") as file:
        next(file)  # grouped column headings
        for row in csv.DictReader(file):
            name = re.sub(r"<[^>]+>", "", row["Model"]).strip()
            checkpoint = base_id(name)
            small = row["Parameters"] not in {"?", "", "-"} and float(row["Parameters"]) <= 10_000_000_000
            instruct = row["Type"] in {"📝", "🤔"}
            # The snapshot labels Ministral *-Reasoning-2512 checkpoints as 📝.
            nonreasoning = row["Type"] == "📝" and "-Reasoning-" not in checkpoint
            eligible = (True, row["Open"] == "✓", small, small and instruct, small and nonreasoning)
            for label, include in zip(SLICES, eligible):
                if include:
                    for language in LANGUAGES:
                        value = row[language].split("±")[0].strip()
                        if value not in {"?", "", "-"}:
                            pool = scores[label][language]
                            pool[checkpoint] = min(pool.get(checkpoint, float("inf")), float(value))
    return scores


def rank(pool):
    """First and last positions occupied by ties in the published precision."""
    score = pool[AMALIA]
    return (1 + sum(value < score for value in pool.values()),
            sum(value <= score for value in pool.values()), len(pool))


def main():
    for label, results in pools().items():
        en, pt = (results[language] for language in LANGUAGES)
        common = en.keys() & pt.keys()
        paired = [rank({name: values[name] for name in common}) for values in (en, pt)]
        winners = sorted(name for name, value in pt.items() if value == min(pt.values()))
        print(f"{label}: EN {rank(en)}, PT {rank(pt)}, matched EN/PT {paired}, PT best {min(pt.values())} {winners}")
        # Other models whose Portuguese rank score lies within
        # AMALIA's own published Portuguese uncertainty (±0.07), i.e. positions that point estimates decide.
        band = sum(abs(value - pt[AMALIA]) <= PT_UNCERTAINTY for name, value in pt.items() if name != AMALIA)
        print(f"  PT models within ±{PT_UNCERTAINTY} of AMALIA: {band}")
        if label == SLICES[-1]:
            for name in sorted(pt, key=lambda x: (pt[x], x))[:15]:
                print(f"  {pt[name]:.2f} {name}")


if __name__ == "__main__":
    main()
