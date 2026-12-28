"""Notable language models since 2023 in Epoch AI's registry (snapshot 2026-12-01).

Recomputes the counts quoted in the Introduction: the country shares of Figure 1.1, the
models with open weights, and how many of those were out before AMALIA was presented.
A model with organizations in several countries is split evenly between them.
"""
import csv
import sys
from collections import Counter
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "snapshots" / "epoch_notable_ai_models_20261201.csv"
SINCE = "2023-01-01"
AMALIA_ANNOUNCED = "2024-11-29"
AMALIA_PRESENTED = "2026-07-01"
EU27 = {
    "Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czech Republic", "Denmark", "Estonia",
    "Finland", "France", "Germany", "Greece", "Hungary", "Ireland", "Italy", "Latvia", "Lithuania",
    "Luxembourg", "Malta", "Netherlands", "Poland", "Portugal", "Romania", "Slovakia", "Slovenia",
    "Spain", "Sweden",
}
EUROPE = EU27 | {"United Kingdom", "Switzerland", "Norway", "Iceland", "Ukraine", "Serbia"}
CPLP = {
    "Angola", "Brazil", "Cabo Verde", "Cape Verde", "Equatorial Guinea", "Guinea-Bissau",
    "Mozambique", "Portugal", "Sao Tome and Principe", "São Tomé and Príncipe", "Timor-Leste",
    "East Timor",
}
# Counts and one-decimal percentages printed in the Introduction.
EXPECTED = {"models": 340, "us_china": 87.1, "europe": 3.3, "eu27": 3.2, "cplp": 0.0,
            "open": 148, "open_before_presentation": 133}


def split(value):
    return [part.strip() for part in (value or "").split(",") if part.strip()]


def load(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return [row for row in csv.DictReader(handle)
                if row["Publication date"] >= SINCE and "Language" in split(row["Domain"])]


def country_shares(rows):
    shares = Counter()
    for row in rows:
        countries = split(row["Country (of organization)"]) or ["Unknown"]
        for country in countries:
            shares[country] += 1 / len(countries)
    return shares


def main(path=SOURCE):
    rows = load(path)
    shares = country_shares(rows)

    def percent(group):
        return round(100 * sum(v for c, v in shares.items() if c in group) / len(rows), 1)

    opened = [r for r in rows if r["Open model weights?"].strip().lower() == "yes"]
    found = {
        "models": len(rows),
        "us_china": percent({"United States of America", "China"}),
        "europe": percent(EUROPE),
        "eu27": percent(EU27),
        "cplp": percent(CPLP),
        "open": len(opened),
        "open_before_presentation": sum(r["Publication date"] < AMALIA_PRESENTED for r in opened),
    }
    print(f"language models since {SINCE}: {found['models']}")
    print(f"share of the United States and China: {found['us_china']}%")
    print(f"share of Europe: {found['europe']}% (EU-27 {found['eu27']}%), CPLP {found['cplp']}%")
    print(f"open weights: {found['open']}")
    for access, count in Counter(r["Model accessibility"] for r in opened).most_common():
        print(f"  {access}: {count}")
    print(f"  published before {AMALIA_ANNOUNCED}: "
          f"{sum(r['Publication date'] < AMALIA_ANNOUNCED for r in opened)}")
    print(f"  published before {AMALIA_PRESENTED}: {found['open_before_presentation']}")
    wrong = {k: (v, EXPECTED[k]) for k, v in found.items() if v != EXPECTED[k]}
    if wrong:
        raise SystemExit(f"differs from the Introduction (found, expected): {wrong}")


if __name__ == "__main__":
    main(*sys.argv[1:])
