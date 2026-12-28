"""Post-hoc XFUND diagnostic, chosen after the results were known.

For each model, count the fields whose returned value repeats the field's own printed label
(for example "Data de nascimento" instead of the date), using the scorer's normalization
(document_protocol.exact) and JSON reader (output_object), and the field accuracy without the
forms that reached the output cap. It explains the field gap between AMALIA and EuroLLM 9B, which the
capped forms alone did not.

The dissertation divides by the fields filled with a value (string_fields_filled): a returned
empty string "" leaves a field unfilled. string_fields_returned also counts empty strings.

Run with Python:  python experiments/document_tasks/label_echo.py
"""
from __future__ import annotations

import json

from common import OUT, exact, journal, journal_path, models, output_object, read_json


def main():
    items = {it["id"]: it for it in read_json(OUT / "inputs.json")["xfund"]["items"]}
    result = {"note": __doc__.strip().splitlines()[0], "models": {}}
    for model in models():
        rows = journal(journal_path(model, "xfund"))
        if len(rows) != len(items):
            raise SystemExit(f"{model['key']}: {len(rows)} rows, expected {len(items)}")
        returned = filled = echoed = 0
        capped = [r for r in rows if r.get("done_reason") == "length"]
        for r in rows:
            obj = output_object(r.get("response") or "")
            for key, label in items[r["id"]]["labels"].items():
                if isinstance(obj.get(key), str):
                    returned += 1
                    filled += exact(obj[key]) != ""
                    echoed += exact(obj[key]) == exact(label)
        uncapped = [r for r in rows if r.get("done_reason") != "length"]
        result["models"][model["key"]] = {
            "group": model["group"],
            "fields_total": sum(r["fields"] for r in rows),
            "fields_correct": sum(r["correct_fields"] for r in rows),
            "string_fields_returned": returned,
            "string_fields_filled": filled,
            "fields_repeating_label": echoed,
            "capped_forms": len(capped),
            "fields_in_capped_forms": sum(r["fields"] for r in capped),
            "fields_correct_uncapped": sum(r["correct_fields"] for r in uncapped),
            "fields_total_uncapped": sum(r["fields"] for r in uncapped),
        }
    path = OUT / "posthoc_label_echo.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for key, m in result["models"].items():
        print(f"{key:14s} label {m['fields_repeating_label']:4d}/{m['string_fields_filled']:4d} filled "
              f"({m['string_fields_returned']:4d} strings)  "
              f"capped {m['capped_forms']:2d} ({m['fields_in_capped_forms']} fields)  "
              f"accuracy without capped {m['fields_correct_uncapped']}/{m['fields_total_uncapped']}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
