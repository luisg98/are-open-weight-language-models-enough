"""European capability lag on the Epoch Capabilities Index (snapshot 2026-11-30).

For each release that set a new European high, report how many months earlier an American
and an Asian model (and, for the text, any non-European open-weight model) first reached at
least the same ECI. A negative lag means the European model got there first.
"""
import csv
import datetime as dt
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "snapshots" / "epoch_eci_scores_20261130.csv"
EUROPE = {"France", "United Kingdom", "Germany", "Spain", "Switzerland", "Italy",
          "Netherlands", "Finland", "Sweden", "Portugal"}
AMERICA = {"United States of America", "Canada"}
ASIA = {"China", "United Arab Emirates", "Japan", "South Korea", "India", "Singapore"}
# The snapshot leaves the country blank on 16 older models; assigned here by developer.
BLANK_COUNTRY_US = ("vicuna", "RedPajama", "PaLM", "open_llama")
PUBLIC_CLOSED_ACCESS = {"API access", "Hosted access (no API)"}


def months(later, earlier):
    return (later - earlier).days / 30.4375


def first_reaching(pool, threshold, key="eci"):
    hits = [m for m in pool if m[key] is not None and m[key] >= threshold]
    return min(hits, key=lambda m: (m["date"], -m["eci"])) if hits else None


def load(path, *, public_only=False):
    rows = []
    for raw in csv.DictReader(path.open(encoding="utf-8")):
        if (public_only and raw["Accessibility group"] != "Open weights"
                and raw["Model accessibility"] not in PUBLIC_CLOSED_ACCESS):
            continue
        country = raw["Country (of organization)"]
        if not country:
            country = ("United States of America" if raw["Model"].startswith(BLANK_COUNTRY_US)
                       else "China")
        rows.append({
            "model": raw["Model"],
            "org": raw["Organization"],
            "country": country,
            "access": raw["Accessibility group"],
            "date": dt.date.fromisoformat(raw["date"]),
            "eci": float(raw["eci"]),
            # Claude 3.5 Sonnet (130) and GPT-5 (150) anchor the scale: their scores are fixed,
            # so the file gives them no interval and the stricter test uses the score itself.
            "low": float(raw["eci_ci_low"] or raw["eci"]),
        })
    return rows


def main(path=SOURCE, *, public_only=False):
    rows = load(Path(path), public_only=public_only)
    # Mistral leads and releases the jointly pretrained Mistral 5 models.
    europe = sorted((m for m in rows if m["country"] in EUROPE
                     or (m["org"].split(",")[0] == "Mistral AI" and "France" in m["country"].split(","))),
                    key=lambda m: (m["date"], -m["eci"]))
    others = [m for m in rows if m not in europe]
    america = [m for m in others if m["country"] in AMERICA]
    asia = [m for m in others if m["country"] in ASIA]
    open_weights = [m for m in others if m["access"] == "Open weights"]

    def report(m):
        cells = []
        for pool, key in ((america, "eci"), (asia, "eci"), (open_weights, "eci"), (america, "low")):
            hit = first_reaching(pool, m["eci"], key)
            cells.append(f"{months(m['date'], hit['date']):.1f} ({hit['model']}, {hit['date']})"
                         if hit else "n/a")
        print(f"{m['model']} | {m['date']} | {m['eci']:.2f} | " + " | ".join(cells))

    best = float("-inf")
    print("model | released | ECI | vs America (match) | vs Asia (match) | vs non-EU open | "
          "vs America, lower bound")
    for m in europe:
        if m["eci"] <= best:
            continue
        best = m["eci"]
        report(m)

    ranked = sorted(rows, key=lambda m: -m["eci"])
    leader = ranked[0]
    eu_best = max(europe, key=lambda m: m["eci"])
    if public_only:
        top_three = "; ".join(f"{row['model']} {row['eci']:.2f}" for row in ranked[:3])
        print(f"\nTop three publicly accessible models: {top_three}")
    print(f"\n{eu_best['model']} ranks {ranked.index(eu_best) + 1} of {len(rows)}; "
          f"leader {leader['model']} {leader['eci']:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
