"""Compare five releases matched by hand across EuroEval, the Epoch Capabilities Index and Artificial Analysis.

Prints each release's best and zero-shot EuroEval validation rows. The links are conservative and preserve
each source's published settings. The Artificial Analysis column needs our dated transcription of its public
leaderboard (30 November 2026), which its terms do not allow us to redistribute, and is left out without it.

    python published_evidence/scripts/matched_leaderboards.py
"""

import csv
import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from euroeval_european_gap import SOURCE as EUROEVAL
from euroeval_european_gap import load as load_euroeval


HERE = Path(__file__).resolve().parents[1]
SNAPSHOTS = HERE / "snapshots"
AA = SNAPSHOTS / "artificial_analysis_frontier_snapshot_20261130.md"
ECI = SNAPSHOTS / "epoch_eci_scores_20261130.csv"

# Keys are the exact ECI Model values. Each value
# gives the AA transcription label and exact EuroEval release ID.
MATCHES = {
    "GPT-6.2 Astra": ("GPT-6.2 Astra (Max)", "gpt-6.2-astra"),
    "GPT-6.2 Sol": ("GPT-6.2 Sol (Max)", "gpt-6.2-sol"),
    "GPT-6 Luna": ("GPT-6 Luna (Max)", "gpt-6-luna"),
    "GLM-5.3-Flash": ("GLM-5.3-Flash (Max)", "zai-org/GLM-5.3-Flash"),
    "Mistral Medium 3.5": ("Mistral Medium 3.5", "mistralai/Mistral-Medium-3.5-128B"),
}
QUASAR = "Quasar 1.2 358B (Max), based on GLM-5.3"


@dataclass(frozen=True)
class FrontierRow:
    rank: int
    index: int
    region: str
    weights: str


def load_aa(text):
    frontier = {}
    for line in text.splitlines():
        if not re.match(r"^\|\s*\d+\s*\|", line):
            continue
        rank, name, _, region, index, _, weights, *_ = (
            cell.strip().removeprefix("**").removesuffix("**") for cell in line.split("|")[1:-1]
        )
        if name in frontier:
            raise ValueError(f"Duplicate AA transcription row: {name}")
        frontier[name] = FrontierRow(int(rank), int(index), region, weights)

    # This release is below the AA transcription table's threshold of 23.
    match, = re.findall(r"\bMistral Medium 3\.5(?: \([^()\n]*\))?: Index (\d+)\b", text)
    return frontier, int(match)


def load_eci(path):
    scores = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["Model"]
            if name in MATCHES:
                if name in scores:
                    raise ValueError(f"Duplicate ECI release: {name}")
                scores[name] = Decimal(row["eci"])
    return scores


def euroeval_validation(rows, release):
    validation = re.compile(rf"{re.escape(release)} \((?:[^)]*, )?val\)")
    scores = {
        row["name"]: Decimal(row["score_text"].split("±")[0].strip())
        for row in rows if validation.fullmatch(row["name"])
    }
    zero_shot = f"{release} (zero-shot, val)"
    if zero_shot not in scores:
        raise ValueError(f"Missing EuroEval zero-shot validation row: {release}")
    return min(scores.values()), scores[zero_shot]


def check_frontier(frontier):
    mistral = frontier["Mistral Large 4 (High)"]
    ahead = [row for row in frontier.values() if row.index > mistral.index]
    regions = Counter(row.region for row in ahead)
    open_weights = sum(row.weights == "open" for row in ahead)
    if (mistral.rank != 33 or mistral.index != 26 or len(ahead) != 32
            or {row.rank for row in ahead} != set(range(1, mistral.rank))
            or regions["US"] + regions["China"] != 31 or regions["not stated"] != 1
            or open_weights != 13):
        raise ValueError(
            f"AA transcription above Mistral Large 4: rank {mistral.rank}, Index {mistral.index}, "
            f"{len(ahead)} ahead from {dict(regions)}, {open_weights} open"
        )
    quasar = frontier[QUASAR].weights
    if quasar != "proprietary":
        raise ValueError(f"AA transcription lists Quasar weights as {quasar!r}, expected proprietary")
    return regions


def main():
    transcription = AA.exists()
    frontier, mistral_medium = load_aa(AA.read_text(encoding="utf-8")) if transcription else ({}, None)
    eci = load_eci(ECI)
    euroeval = load_euroeval(EUROEVAL)
    print("Release               AA     ECI  EuroEval best  zero-shot")
    for name, (aa_name, euroeval_id) in MATCHES.items():
        aa = "--" if not transcription else mistral_medium if name == "Mistral Medium 3.5" else frontier[aa_name].index
        best, zero_shot = euroeval_validation(euroeval, euroeval_id)
        print(f"  {name:20} {aa:>2}  {eci[name]:6.2f}  {best:13.2f}  {zero_shot:9.2f}")
    if transcription:
        regions = check_frontier(frontier)
        print(f"AA transcription: 32 above Mistral Large 4 (High), {regions['US']} US, "
              f"{regions['China']} China, 1 unassigned, 13 open weights; Quasar 1.2 proprietary")
    else:
        print(f"SKIP Artificial Analysis: {AA.name} is not redistributed")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, ArithmeticError) as error:
        raise SystemExit(f"Matched leaderboard verification failed: {error}") from error
