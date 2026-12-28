"""European vs non-European models on the EuroEval European leaderboard (data 2026-11-27).

The CSV was extracted from https://euroeval.com/assets/european_generative-B19Yig7q.js
(notes file: "Last updated: 2026-11-27 17:44:30 CET"). Prints each developer's best
ranked row, how many distinct models beat Europe's best entries, and the best model of
10B parameters or fewer per region, the cutoff used in the dissertation (an 11B cutoff gives
the same three models). Rank score: lower is better.
"""
import csv
import re
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "snapshots" / "euroeval_european_generative_20261127.csv"
EUROPE = {"mistralai", "swiss-ai", "NbAiLab", "danish-foundation-models", "OpenLLM-France",
          "amalia-llm", "speakleash", "PleIAs", "Aleph-Alpha", "occiglot", "AI-Sweden-Models",
          "openGPT-X", "BSC-LT", "mii-llm", "domyn", "openeurollm", "utter-project"}
AMERICA = {"OpenAI", "Anthropic", "Google", "nvidia", "meta-llama", "deepcogito", "LiquidAI",
           "xai", "allenai", "HuggingFaceTB", "CohereLabs"}
ASIA = {"Qwen", "zai-org", "deepseek", "inclusionAI", "AIDC-AI", "LGAI-EXAONE"}


def developer(name):
    if name.startswith(("gpt-", "openai/")):
        return "OpenAI"
    if name.startswith("claude-"):
        return "Anthropic"
    org = name.split("/")[0]
    if org.lower() == "anthropic":
        return "Anthropic"
    return "Google" if org in ("google", "gemini") else org


def region(dev):
    if dev in EUROPE:
        return "Europe"
    if dev in AMERICA:
        return "America"
    return "Asia" if dev in ASIA else "unknown"


def base_id(name):
    return re.sub(r"\s*\(.*\)$", "", name).split("#")[0]


def load(path):
    rows = list(csv.reader(path.open(encoding="utf-8")))
    header, data = rows[1], rows[2:]
    col = {k: i for i, k in enumerate(header)}
    ranked = []
    for r in data:
        if r[col["Rank"]].strip() in ("", "-", "?"):
            continue
        link = re.search(r">([^<]+)</a>", r[col["Model"]])
        name = (link.group(1) if link else r[col["Model"]]).strip()
        params = r[col["Parameters"]]
        dev = developer(name)
        ranked.append({
            "name": name, "dev": dev, "region": region(dev),
            "rank": int(r[col["Rank"]]),
            "score": float(r[col["Rank score"]].split("±")[0]),
            "score_text": r[col["Rank score"]],
            "params_b": float(params) / 1e9 if params not in ("?", "") else None,
            "from_scratch": r[col["Trained from scratch"]],
        })
    return ranked


def main(path=SOURCE):
    sys.stdout.reconfigure(encoding="utf-8")
    ranked = load(Path(path))
    print(f"ranked rows: {len(ranked)}; distinct models: {len({base_id(m['name']) for m in ranked})}")

    best = {}
    for m in ranked:
        if m["dev"] not in best or m["score"] < best[m["dev"]]["score"]:
            best[m["dev"]] = m
    print("\nbest row per developer")
    for m in sorted(best.values(), key=lambda m: m["score"]):
        size = f"{m['params_b']:.1f}B" if m["params_b"] else "n/d"
        print(f"{m['region']:8} {m['dev']:25} rank {m['rank']:3} {m['score_text']:12} {size:>7} "
              f"scratch {m['from_scratch']} | {m['name']}")

    best_by_model = {}
    for m in ranked:
        k = base_id(m["name"])
        if k not in best_by_model or m["score"] < best_by_model[k]["score"]:
            best_by_model[k] = m
    for ref in ("NbAiLab/borealis2-31b-preview", "mistralai/Mistral-Medium-3.5-128B"):
        threshold = best_by_model[ref]["score"]
        ahead = [m for m in best_by_model.values() if m["score"] < threshold]
        counts = {g: sum(m["region"] == g for m in ahead) for g in ("America", "Asia", "Europe")}
        print(f"\nahead of {ref} ({threshold}): {len(ahead)} distinct models {counts}")

    print("\nbest model of 10B parameters or fewer per region")
    for g in ("America", "Asia", "Europe"):
        small = [m for m in ranked if m["region"] == g and m["params_b"] and m["params_b"] <= 10]
        m = min(small, key=lambda m: m["score"])
        print(f"{g:8} rank {m['rank']} {m['score_text']} {m['params_b']:.2f}B {m['name']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
