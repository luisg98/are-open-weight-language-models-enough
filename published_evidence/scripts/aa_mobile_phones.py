"""Artificial Analysis Mobile Device Benchmark Set and Pipette phone measurements (2026-11-30).

Both CSVs were extracted from the props of the ConsumerDeviceExplorer component embedded in
https://artificialanalysis.ai/hardware-inference-stack/mobile-phones, fetched 2026-11-30.
  aa_mobile_builds_20261130.csv        one row per quantized build and context cap (16K or 64K):
                                       component scores, output tokens, share of generations
                                       stopped by the context cap
  aa_mobile_measurements_20261130.csv  Pipette measurements per device, build, metric and prompt
                                       length (256-4096 tokens, 256-token response).
                                       Units: end_to_end_latency and ttft in ms, peak_memory in
                                       bytes, decode/prefill_throughput in tokens/s.

Average score = simple mean of BFCL (subset), IFBench, AA-Omniscience, GPQA Diamond and
MATH-500, where the AA-Omniscience component is the mean of accuracy and (1 - hallucination
rate), as the methodology page states. This reproduces the launch article's published values
(LFM2.5-2.6B 63, Nanbeige4.2-3B 63, Qwen3.5 9B (Reasoning) 61, LFM2.5-230M 27).
The two CSVs are not redistributed (Artificial Analysis terms). To rerun, extract them from a capture of
that page dated 30 November 2026 and place them in ../snapshots; their SHA-256 are below.
"""
import csv
import decimal
import hashlib
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "snapshots"
BUILDS = HERE / "aa_mobile_builds_20261130.csv"
MEAS = HERE / "aa_mobile_measurements_20261130.csv"
SHA = {BUILDS.name: "6a09cd17e4da397d4ec7c8d9883b5305b2e253f18321640cd42af3c84948ce6f",
       MEAS.name: "ade6d8e104d3c3e4b01877e6f1c944d12f6ea808a058040b3e5e5717f72cabf0"}
PHONES = ["iPhone 18 Pro", "iPhone 17 Pro", "Galaxy S26 Ultra", "Pixel 11 Pro"]
# The dense 4-bit builds of 8B to 9B parameters. LFM2.5-8B-A1B is a mixture of experts, and Gemma 4 E4B, 8B in
# total, uses 4.5B per token.
DENSE_8B_9B = ["granite-4-2-8b-q4km", "ministral-3-8b-q4km", "qwen3-5-9b-q4km", "mimo-v2-6-distill-qwen-9b-q4km",
               "ornith-1-5-9b-q4_k_m", "nvidia-nemotron-nano-9b-v2-reasoning-q4km"]
RQ1_OVERLAP = ["lfm3-1-7b-q4km", "qwen3-5-9b-q4km", "gemma-4-e4b-q4km",
               "qwen3-5-4b-q4km", "ministral-3-3b-q4km"]


def score(r):
    keys = ["bfcl_small", "ifbench", "omniscience_accuracy", "omniscience_hallucination_rate",
            "gpqa", "math_500"]
    if any(r[k] == "" for k in keys):
        return None
    omni = (float(r["omniscience_accuracy"]) + 1 - float(r["omniscience_hallucination_rate"])) / 2
    parts = [float(r["bfcl_small"]), float(r["ifbench"]), omni, float(r["gpqa"]), float(r["math_500"])]
    return 100 * sum(parts) / 5


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if not (BUILDS.exists() and MEAS.exists()):
        print("SKIP Artificial Analysis phones: the two CSVs are not redistributed")
        return
    for path in (BUILDS, MEAS):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != SHA[path.name]:
            sys.exit(f"{path.name}: sha256 mismatch ({digest})")
    builds = [r for r in csv.DictReader(BUILDS.open(encoding="utf-8"))
              if r["served_context_tokens"] == "16384"]
    m = defaultdict(dict)
    for r in csv.DictReader(MEAS.open(encoding="utf-8")):
        m[(r["slug"], r["device"])][(r["metric"], int(r["prompt_tokens"]))] = float(r["value"])

    scored = [(score(b), b) for b in builds if score(b) is not None]
    print(f"16K builds: {len(builds)}, scored: {len(scored)}")
    for phone in PHONES:
        missing = [b["name"] for b in builds if not m.get((b["slug"], phone))]
        print(f"{phone}: measured {len(builds) - len(missing)}; not measured: {missing}")

    print("\niPhone 17 Pro, 1,024-token prompt + 256-token response")
    print("score | E2E s | TTFT s | decode tok/s | peak GB | build")
    pts = []
    for s, b in sorted(scored, key=lambda x: -x[0]):
        d = m.get((b["slug"], "iPhone 17 Pro"), {})
        if not d:
            print(f"{s:5.1f} |   --  |   --   |     --       |   --    | {b['name']}")
            continue
        e2e = d[("end_to_end_latency", 1024)] / 1000
        pts.append((e2e, s, b["name"]))
        tag = "  [RQ1]" if b["slug"] in RQ1_OVERLAP else ""
        print(f"{s:5.1f} | {e2e:5.1f} | {d[('ttft', 1024)] / 1000:6.2f} | "
              f"{d[('decode_throughput', 1024)]:12.1f} | {d[('peak_memory', 1024)] / 1e9:7.2f} | "
              f"{b['name']}{tag}")
    best, front = -1.0, []
    for e2e, s, name in sorted(pts):
        if s > best:
            front.append(f"{name} ({s:.0f}, {e2e:.1f} s)")
            best = s
    print("\nScore-vs-time Pareto front:", "; ".join(front))

    # The timing comparison across phones: every scored Q4_K_M build measured on all four. The two other builds
    # measured on all four are in Q2_0.
    def seconds(slug, phone):
        return m[(slug, phone)][("end_to_end_latency", 1024)] / 1000

    complete = {b["slug"]: b["quant"] for _, b in scored
                if all(("end_to_end_latency", 1024) in m.get((b["slug"], p), {}) for p in PHONES)}
    common = sorted((s for s, quant in complete.items() if quant == "Q4_K_M"), key=lambda s: seconds(s, "iPhone 17 Pro"))
    assert (len(complete), len(common)) == (33, 31), (len(complete), len(common))
    print("\nEnd-to-end seconds at a 1,024-token prompt, by phone")
    for slug in common:
        print(f"{slug:42} " + " | ".join(f"{seconds(slug, p):5.1f}" for p in PHONES)
              + f" | Pixel/iPhone17 {seconds(slug, 'Pixel 11 Pro') / seconds(slug, 'iPhone 17 Pro'):.1f}x")

    def times_iphone_17(slugs):
        ratios = [seconds(s, p) / seconds(s, "iPhone 17 Pro") for s in slugs for p in PHONES[2:]]
        return f"{len(slugs)} builds: Android phones {min(ratios):.1f} to {max(ratios):.1f} times the iPhone 17 Pro"

    faster = sum(max(seconds(s, p) for p in PHONES[:2]) < min(seconds(s, p) for p in PHONES[2:]) for s in complete)
    newer = [1 - seconds(s, "iPhone 18 Pro") / seconds(s, "iPhone 17 Pro") for s in common]
    print(f"\nBoth iPhones faster than both Android phones with {faster} of {len(complete)} builds")
    print(f"Q4_K_M, {times_iphone_17(common)}; iPhone 18 Pro {min(newer):.0%} to {max(newer):.0%} less, "
          f"median {statistics.median(newer):.0%}")
    print(f"Q2_0, {times_iphone_17([s for s in complete if s not in common])}")
    memory = [m[(s, "iPhone 17 Pro")][("peak_memory", 1024)] / 1e9 for s in DENSE_8B_9B]
    times = [seconds(s, "iPhone 17 Pro") for s in DENSE_8B_9B]
    print(f"Dense 4-bit builds of 8B to 9B on the iPhone 17 Pro: {len(times)}, {min(times):.1f} to {max(times):.1f} s, "
          f"{min(memory):.1f} to {max(memory):.1f} GB")
    moe = next(b for b in builds if b["slug"] == "lfm2-5-8b-a1b-q4km")
    print(f"{moe['name']}: {score(moe):.0f} points, {seconds(moe['slug'], 'iPhone 17 Pro'):.1f} s, "
          f"{m[(moe['slug'], 'iPhone 17 Pro')][('peak_memory', 1024)] / 1e9:.1f} GB")

    print("\nTime to first token (s) by prompt length")
    for slug in ["lfm3-1-7b-q4km", "qwen3-5-4b-q4km"]:
        for phone in PHONES:
            d = m.get((slug, phone), {})
            cells = " ".join(f"{p}:{d[('ttft', p)] / 1000:.1f}" for p in (256, 512, 1024, 2048, 4096)
                             if ("ttft", p) in d)
            print(f"{slug:18} {phone:17} {cells}")

    print("\nShare of generations stopped by the 16K context cap, and output tokens per pass")
    for b in sorted(builds, key=lambda b: -float(b["context_cap_rate"] or 0))[:6]:
        print(f"{b['name']:40} {float(b['context_cap_rate']):6.1%}  {int(b['index_output_tokens']):,}")
    for slug in ["gemma-4-e4b-q4km", "lfm3-1-7b-q4km"]:
        b = next(b for b in builds if b["slug"] == slug)
        print(f"{b['name']:40} {float(b['context_cap_rate']):6.1%}  {int(b['index_output_tokens']):,}")

    # What LFM3-1.7B's score rests on, and how much
    # factual knowledge (AA-Omniscience accuracy) any build that fits a phone shows.
    print("\nLFM3-1.7B components (BFCL, IFBench, Omniscience accuracy / hallucination, GPQA, MATH-500)")
    b = next(b for b in builds if b["slug"] == "lfm3-1-7b-q4km")
    print("  " + ", ".join(f"{k} {float(b[k]):.3f}" for k in (
        "bfcl_small", "ifbench", "omniscience_accuracy", "omniscience_hallucination_rate",
        "gpqa", "math_500")))
    accuracy = sorted((float(b["omniscience_accuracy"]), b["name"]) for _, b in scored)
    median = statistics.median(a for a, _ in accuracy)
    print(f"Knowledge accuracy over {len(accuracy)} scored builds: max {accuracy[-1][0]:.1%} "
          f"({accuracy[-1][1]}), median {median:.1%}")

    # Component scores in percent, rounded half up.
    def pct(x):
        return int(decimal.Decimal(str(100 * float(x))).quantize(0, decimal.ROUND_HALF_UP))

    print("\nComponents: score & BFCL & IFBench & knowledge correct & GPQA & MATH-500")
    for slug in ["lfm3-1-7b-q4km", "ling-3-0-tiny-q4km", "ternary-bonsai-2-2b-q2_0",
                 "minicpm5-1b-q4km", "lfm2-5-230m-q4km", "granite-4-2-8b-q4km",
                 "qwen3-5-9b-q4km", "gemma-4-e4b-q4km", "qwen3-5-4b-q4km", "ministral-3-3b-q4km"]:
        b = next(b for b in builds if b["slug"] == slug)
        cells = [pct(score(b) / 100)] + [pct(b[k]) for k in (
            "bfcl_small", "ifbench", "omniscience_accuracy", "gpqa", "math_500")]
        print(f"{b['name']:40} " + " & ".join(str(c) for c in cells))


if __name__ == "__main__":
    main()
