"""Recalculate the frontier comparison from the publisher snapshots captured on 21 December 2026.

EuroEval and the Epoch Capabilities Index are in ../snapshots. The Artificial Analysis part needs a copy of
https://artificialanalysis.ai/leaderboards/models as captured that day, which its terms do not allow us to
redistribute: with the file in ../snapshots (its SHA-256 is below) the cost comparison runs too, otherwise it
is skipped.
"""

import csv
import hashlib
import statistics
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import epoch_european_lag as epoch
import euroeval_european_gap as euroeval

SNAPSHOTS = Path(__file__).resolve().parents[1] / "snapshots"
AA_HTML = SNAPSHOTS / "artificial_analysis_leaderboard_20261221_1954.html"
ECI_CSV = SNAPSHOTS / "epoch_eci_scores_updated_20261221.csv"
EUROEVAL_CSV = SNAPSHOTS / "euroeval_european_generative_20261221.csv"
# The dissertation converts every cost at the ECB rate of 30 November 2026 (usd_to_eur.py).
ECB_CSV = SNAPSHOTS / "ecb_eurusd_20261123_20261130.csv"
SOURCE_SHA256 = {
    AA_HTML.name: "6cc33653f8fa5cf5dcf6ddadbbc3029e426187bb078b51db62b487d79491f4a1",
    ECI_CSV.name: "ac7c1c8abca2441997cbec54c45f9b8dd6a2eb64a0e938dbfefc55f453ecb945",
    EUROEVAL_CSV.name: "0cb1e8a0b828b12d0860dc197de47bc6ef9aede1fe0f133e1d55b794cd15e9e9",
    ECB_CSV.name: "8253dc2eb3ddeb0ee0bd4040af3fe94efb7732cce61bbb16dabfc4a76de7f6b4",
}
REGIONS = {
    **dict.fromkeys(("Anthropic", "OpenAI", "Google", "Meta", "Amazon", "SpaceXAI",
                     "Thinking Machines", "Reflection", "NVIDIA", "Subquadratic"), "US"),
    **dict.fromkeys(("Kimi", "MiniMax", "Alibaba", "DeepSeek", "Z.ai", "StepFun",
                     "Tencent", "InclusionAI", "Baidu", "Xiaomi"), "China"),
    "Mistral": "Europe", "Upstage": "South Korea", "Cohere": "Canada",
}


class LeaderboardParser(HTMLParser):
    """Extract the server-rendered current-model table, including model links."""

    def __init__(self):
        super().__init__()
        self.in_table = False
        self.row = None
        self.cell = None
        self.rows = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "table":
            self.in_table = True
        if not self.in_table:
            return
        if tag == "tr":
            self.row = []
        if tag in ("td", "th") and self.row is not None:
            self.cell = {"text": [], "alt": [], "links": []}
        if self.cell is not None:
            if tag == "img" and attributes.get("alt"):
                self.cell["alt"].append(attributes["alt"])
            if tag == "a" and attributes.get("href"):
                self.cell["links"].append(attributes["href"])

    def handle_data(self, data):
        if self.cell is not None:
            self.cell["text"].append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.cell["text"] = " ".join(" ".join(self.cell["text"]).split())
            self.row.append(self.cell)
            self.cell = None
        if tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None
        if tag == "table":
            self.in_table = False


def load_aa():
    parser = LeaderboardParser()
    parser.feed(AA_HTML.read_text(encoding="utf-8"))
    assert [cell["text"] for cell in parser.rows[1][:3]] == [
        "Model", "Artificial Analysis Intelligence Index", "Cost per Task USD"]
    rows = []
    for row in parser.rows[2:]:
        if not row[1]["text"].isdigit():
            continue
        developer, = row[0]["alt"]
        cost = row[2]["text"]
        rows.append({
            "display_position": len(rows) + 1,
            "model": row[0]["text"], "developer": developer,
            "region": REGIONS.get(developer, "unverified"),
            "index": int(row[1]["text"]),
            "cost_usd": float(cost.removeprefix("$").replace(",", "")) if cost.startswith("$") else None,
            "model_url": "https://artificialanalysis.ai" + row[-1]["links"][0],
        })
    assert len({row["model_url"] for row in rows}) == len(rows)
    assert all(a["index"] >= b["index"] for a, b in zip(rows, rows[1:]))
    return rows, len(parser.rows) - 2


def usd_per_eur():
    with ECB_CSV.open(encoding="utf-8") as handle:
        return float(next(row["OBS_VALUE"] for row in csv.DictReader(handle)
                          if row["TIME_PERIOD"] == "2026-11-30"))


def cost_comparison():
    aa, total = load_aa()
    rate = usd_per_eur()
    best = next(row for row in aa if row["region"] == "Europe")
    above = [row for row in aa if row["index"] > best["index"]]
    print(f"AA v5.1: {len(aa)} scored releases of {total} displayed; {best['model']} at {best['index']}; "
          f"{len(above)} higher {dict(Counter(row['region'] for row in above))}")
    for band in (3, 2, 1):
        peers = [row for row in aa if row["region"] not in ("Europe", "unverified")
                 and abs(row["index"] - best["index"]) <= band and row["cost_usd"] is not None]
        median = statistics.median(row["cost_usd"] for row in peers)
        print(f"  +/- {band}: {len(peers)} peers, median EUR {median/rate:.4f}, "
              f"European EUR {best['cost_usd']/rate:.4f}, ratio {best['cost_usd']/median:.4f}")
        print("   ", "; ".join(f"{row['model']} {row['index']} ${row['cost_usd']}" for row in peers))
    plotted = [row for row in aa if row["index"] >= 23 and row["cost_usd"] is not None]
    record = -1
    print(f"  Cost plot: {len(plotted)} releases; Pareto frontier:")
    for row in sorted(plotted, key=lambda row: (row["cost_usd"], -row["index"])):
        if row["index"] > record:
            print(f"    {row['model']}: {row['index']}, EUR {row['cost_usd']/rate:.4f}")
            record = row["index"]


def main():
    for name, expected in SOURCE_SHA256.items():
        if name == AA_HTML.name and not AA_HTML.exists():
            continue
        if hashlib.sha256((SNAPSHOTS / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Source snapshot checksum differs: {name}")
    if AA_HTML.exists():
        cost_comparison()
    else:
        print(f"SKIP Artificial Analysis: {AA_HTML.name} is not redistributed")
    print("\nEuroEval (11 December update):")
    euroeval.main(EUROEVAL_CSV)
    print("\nECI (21 December update, publicly accessible models):")
    epoch.main(ECI_CSV, public_only=True)


if __name__ == "__main__":
    main()
