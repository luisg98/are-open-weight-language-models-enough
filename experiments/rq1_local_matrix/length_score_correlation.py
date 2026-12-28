"""Answer length and score on the document benchmarks of the laptop matrix, in visible words.

The runtime's generated-token counts include hidden reasoning (LFM3-1.7B generated about 1,065 tokens
per Qasper item but returned 27 words), so this check counts the words of the visible answer that the
scorer read, across configurations (means) and within each configuration (items), and repeats the
across-configuration correlation without LFM3-1.7B. Offline:

    python experiments/rq1_local_matrix/length_score_correlation.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rq1_matrix", HERE / "analyze_matrix.py")
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def main() -> None:
    cells = a.load_items(a.ARCHIVE)
    for bench in ("longbench_qasper", "longbench_multinews"):
        words, tokens, score, within = {}, {}, {}, []
        for m in a.MODELS:
            recs = cells[(m, bench)]
            w = np.array([len(d["response"].split()) for d in recs], float)
            s = np.array([d["score"] for d in recs])
            words[m], tokens[m], score[m] = w.mean(), np.mean([d["out_tokens"] or 0 for d in recs]), s.mean()
            if w.std() > 0 and s.std() > 0:
                within.append(np.corrcoef(w, s)[0, 1])
        ms = list(a.MODELS)
        r_words = np.corrcoef([words[m] for m in ms], [score[m] for m in ms])[0, 1]
        r_tokens = np.corrcoef([tokens[m] for m in ms], [score[m] for m in ms])[0, 1]
        rest = [m for m in ms if m != "lfm3_1_7b"]
        r_rest = np.corrcoef([words[m] for m in rest], [score[m] for m in rest])[0, 1]
        print(f"{bench}: across configurations r = {r_words:.2f} in visible words "
              f"({r_rest:.2f} without LFM3-1.7B; {r_tokens:.2f} in generated tokens); "
              f"within configurations median r = {np.median(within):.2f}")
        for m in ms:
            print(f"  {m:16s} {words[m]:6.1f} words {tokens[m]:7.1f} generated tokens  score {100 * score[m]:.2f}")


if __name__ == "__main__":
    main()
