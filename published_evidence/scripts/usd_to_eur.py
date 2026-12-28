"""Converts every monetary value of the dissertation from US dollars to euros.

The dissertation reports money in euros. Prices published in US dollars are converted at the
European Central Bank's euro foreign exchange reference rate of 30 November 2026, the date of the
Artificial Analysis snapshot. The rate is read
from ecb_eurusd_20261123_20261130.csv, downloaded from the ECB Data Portal on 2026-12-01:
https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A?startPeriod=2026-11-23&endPeriod=2026-12-01&format=csvdata

Each euro value is converted from the exact dollar value, not from a rounded one. Ratios between
prices do not depend on the currency and are left as published.

    python published_evidence/scripts/usd_to_eur.py
"""
import csv
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "snapshots" / "ecb_eurusd_20261123_20261130.csv"
DATE = "2026-11-30"

# RQ1 proprietary comparison (proprietary models): 30 November 2026 list prices, USD per million
# tokens (input, output).
PRICES = {"Budget": (0.10, 0.50), "Mid-tier": (2.00, 10.00), "Flagship": (8.00, 40.00)}
# Input tokens, output tokens and items per pass for each benchmark of the RQ1 matrix.
WORKLOAD = {
    "GSM8K": (70, 124, 300),
    "HumanEval+": (200, 250, 164),
    "Qasper": (4700, 23, 200),
    "MultiNews": (2750, 560, 200),
    "IFEval": (100, 297, 541),
}

# RQ3 cost at equal capability (Europe and the frontier), from the Artificial Analysis snapshot:
# index, USD per million input tokens, per million output tokens, and per index task.
MISTRAL = "Mistral Large 4 (High)"
BAND = {
    "MiniMax-M3.1-Flash": (29, 0.15, 0.60, 0.49),
    "Step 5 Preview": (29, 1.00, 2.70, 3.94),
    "Qwen3.8-Flash-Next": (28, 0.15, 0.47, 0.57),
    "GLM-5.3-Flash (Max)": (28, 0.15, 0.50, 0.58),
    "GPT-6 Luna (Max)": (28, 0.10, 0.50, 0.15),
    "MiMo-V2.6-Flash": (27, 0.14, 0.28, 0.13),
    MISTRAL: (26, 0.70, 2.10, 2.06),
    "Muse Spark Open (Xhigh)": (25, 1.25, 4.25, 1.77),
    "DeepSeek V4 Pro (Max)": (23, 1.32, 3.96, 1.77),
}
QUASAR_TASK_USD = 0.13  # Quasar 1.2 358B, excluded from the band

# Scale of API use: Claude Code costs across
# enterprise deployments, USD per developer, from https://code.claude.com/docs/en/costs (accessed
# 2026-12-19; the page carries no date). Converted at the same 30 November 2026 rate as the rest.
CLAUDE_CODE_USD = {
    "average per active day": 13,
    "90% of users below, per active day": 30,
    "per month, low": 150,
    "per month, high": 250,
}


def rate() -> float:
    with SOURCE.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["TIME_PERIOD"] == DATE:
                return float(row["OBS_VALUE"])
    raise SystemExit(f"no ECB reference rate for {DATE} in {SOURCE.name}")


def main() -> None:
    usd_per_eur = rate()

    def eur(usd: float) -> float:
        return usd / usd_per_eur

    print(f"ECB reference rate {DATE}: 1 EUR = {usd_per_eur} USD")

    print("\nRQ1 API list prices (30 November 2026), EUR per million tokens: input, output")
    for model, (p_in, p_out) in PRICES.items():
        print(f"  {model}: {eur(p_in):.2f}, {eur(p_out):.2f}")

    print("\nRQ1 estimated cost per request, EUR")
    totals = dict.fromkeys(PRICES, 0.0)
    for bench, (t_in, t_out, items) in WORKLOAD.items():
        cells = []
        for model, (p_in, p_out) in PRICES.items():
            usd = t_in * p_in / 1e6 + t_out * p_out / 1e6
            totals[model] += items * usd
            cells.append(f"{model} {eur(usd):.4f}")
        print(f"  {bench}: " + ", ".join(cells))
    print("\nRQ1 fees, EUR (convert at full precision before rounding)")
    for model, usd in totals.items():
        p_in, p_out = PRICES[model]
        def per_thousand(bench: str) -> float:
            inputs, outputs, _ = WORKLOAD[bench]
            return eur(inputs * p_in + outputs * p_out) / 1000
        short, long = per_thousand("IFEval"), per_thousand("MultiNews")
        print(f"  {model}: 1K short {short:.2f}, 1K long {long:.2f}, "
              f"one pass {eur(usd):.2f}, monthly (2K short + 1K long) {2*short + long:.2f}")

    print("\nRQ3 band, EUR: per million input tokens, per million output tokens, per task")
    for model, (_, p_in, p_out, task) in BAND.items():
        print(f"  {model}: {eur(p_in):.2f}, {eur(p_out):.2f}, {eur(task):.2f}")
    m_index, _, _, m_task = BAND[MISTRAL]
    others = sorted(v[3] for k, v in BAND.items() if k != MISTRAL)
    mid = len(others) // 2
    median = (others[mid - 1] + others[mid]) / 2 if len(others) % 2 == 0 else others[mid]
    better_cheaper = [v[3] for k, v in BAND.items() if v[0] > m_index and v[3] < m_task]
    print(f"  median per task of the non-European band: {median} USD = {eur(median):.2f} EUR "
          f"({m_task / median:.1f} times below Mistral Large 4)")
    print(f"  {len(better_cheaper)} higher-scoring, cheaper models per task: "
          f"{eur(min(better_cheaper)):.2f} to {eur(max(better_cheaper)):.2f} EUR, against "
          f"{eur(m_task):.2f} EUR ({m_task / max(better_cheaper):.1f} to "
          f"{m_task / min(better_cheaper):.0f} times less)")
    print(f"  Quasar 1.2 358B per task: {eur(QUASAR_TASK_USD):.2f} EUR")

    print("\nClaude Code cost per developer (enterprise deployments), EUR")
    for label, usd in CLAUDE_CODE_USD.items():
        print(f"  {label}: {usd} USD = {eur(usd):.2f} EUR")

    # Sensitivity of the cost ratio to the width of the band: the same peers, restricted to within 1, 2 or 3 index points of Mistral Large 4.
    print("\nRQ3 band width sensitivity (non-European peers within +/- w index points)")
    for width in (1, 2, 3):
        peers = {k: v for k, v in BAND.items() if k != MISTRAL and abs(v[0] - m_index) <= width}
        costs = sorted(v[3] for v in peers.values())
        half = len(costs) // 2
        med = (costs[half - 1] + costs[half]) / 2 if len(costs) % 2 == 0 else costs[half]
        print(f"  +/-{width}: {len(costs)} peers ({', '.join(sorted(peers))}); median {med:.3f} USD = "
              f"{eur(med):.2f} EUR; Mistral Large 4 = {m_task / med:.2f} times the median")


if __name__ == "__main__":
    main()
