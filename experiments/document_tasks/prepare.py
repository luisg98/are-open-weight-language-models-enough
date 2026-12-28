"""Select every eligible document item and exclude the papers of the LongBench Qasper set.

Run alone, rebuilds the item lists from the raw sources (download_data.py; the LongBench archive
is downloaded for the overlap check) and compares them with the frozen results/document_tasks/inputs.json.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import unicodedata
from zipfile import ZipFile

from common import OUT, RAW, ROOT, RQ1, SEED, PROTOCOL, digest, exact, read_json, text_hash
from document_protocol import qasper_references, seeded_rank
from rq1.common import download

QASPER = RAW / "qasper-test-v0.3.json"
XFUND = {split: RAW / f"xfund-pt-v1.0-{split}.json" for split in ("train", "val")}
Q_PREFIX = (
    "Answer the question using the article. Use the exact words in the article for "
    "short factual answers. For a yes-or-no question, answer yes or no. "
    'Return one JSON object with the keys "answer" (string) and "evidence" '
    "(array of integer paragraph numbers). Cite only the paragraphs needed "
    'to support the answer. If the article cannot answer the question, use '
    '"unanswerable" and an empty array.\n\nArticle\n'
)
X_PREFIX = (
    "Extrai os valores dos campos pedidos a partir da transcrição do formulário. "
    "Os números nas linhas indicam a posição do texto (horizontal, vertical). "
    "Devolve apenas um objeto JSON com as chaves indicadas e o texto exato de "
    'cada valor. Se um valor estiver em falta, usa "".\n\n'
)


def paragraphs(paper):
    texts = [paper["title"], paper["abstract"]]
    texts.extend(p for section in paper["full_text"] for p in section["paragraphs"])
    return [p.strip() for p in texts if p.strip()]


def paper_document(paper):
    return "\n\n".join(f"[{i}] {p}" for i, p in enumerate(paragraphs(paper), 1))


def transcription(doc):
    width, height = doc["img"]["width"], doc["img"]["height"]
    return "\n".join(f"({100*r['box'][0]//width},{100*r['box'][1]//height}) {r['text']}"
                     for r in doc["document"] if r["text"].strip())


def prompt_parts(task, item, document):
    if task == "qasper":
        return Q_PREFIX, document, f"\n\nQuestion\n{item['question']}"
    return X_PREFIX + f"Campos pedidos\n{item['labels']}\n\nTranscrição\n", document, ""


def normal(text):
    # Ignore differences in whitespace, punctuation, casing and Unicode forms
    # between Qasper article text and the LongBench serialization.
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def longbench_data():
    source_lock = RQ1 / "sources.lock.json"
    spec = read_json(source_lock)["sources"]["longbench"]
    dataset = spec["dataset"]
    url = f"https://huggingface.co/datasets/{dataset['id']}/resolve/{dataset['revision']}/data.zip"
    expected = read_json(ROOT / "results/rq1_local_matrix/datasets.manifest.json")["artifacts"]
    archive_spec = next(v for k, v in expected.items() if k.replace("\\", "/") == "downloads/longbench/data.zip")
    archive = download(url, RAW / "longbench-data.zip", archive_spec["sha256"])
    with ZipFile(archive) as z:
        member, = [name for name in z.namelist() if name.split("/")[-1] == "qasper.jsonl"]
        data = z.read(member)
    entries = [json.loads(line) for line in data.splitlines() if line.strip()]
    if len(entries) != 200:
        raise ValueError("Unexpected RQ1 LongBench Qasper size")
    return entries, {"repository": spec["repository"], "code_revision": spec["revision"], "dataset": dataset["id"],
                     "dataset_revision": dataset["revision"], "url": url, "archive_sha256": digest(archive),
                     "member": member, "member_sha256": sha256(data).hexdigest(),
                     "source_lock_sha256": digest(source_lock), "contexts": len(entries)}


def exclusions(papers, entries):
    """Use normalized titles/abstracts and distinctive full-text paragraphs."""
    fingerprints = {}
    for pid, paper in papers.items():
        title, abstract = normal(paper["title"]), normal(paper["abstract"])
        # A long contiguous paragraph is robust to added section headings.
        body = [normal(p) for p in paragraphs(paper)[2:]]
        body = [p for p in body if len(p.split()) >= 40]
        fingerprints[pid] = (title, abstract, body)
    matched, unmatched = defaultdict(list), []
    for idx, row in enumerate(entries):
        context = normal(row["context"])
        candidates = []
        for pid, (title, abstract, body) in fingerprints.items():
            title_match = bool(title) and (" " + title + " ") in (" " + context + " ")
            abstract_match = len(abstract.split()) >= 20 and abstract in context
            body_matches = sum(p in context for p in body)
            if abstract_match or (title_match and body_matches >= 1) or body_matches >= 2:
                candidates.append((pid, title_match, abstract_match, body_matches))
        lid = str(row.get("_id", idx))
        if not candidates:
            unmatched.append(lid)
            continue
        if len(candidates) != 1:
            raise ValueError(f"Ambiguous LongBench context {lid}: {candidates}")
        pid, title, abstract, body = candidates[0]
        matched[pid].append({"longbench_id": lid, "title_match": title, "abstract_match": abstract,
                             "matching_body_paragraphs": body})
    return dict(matched), unmatched


def build_qasper():
    papers = read_json(QASPER)
    entries, source = longbench_data()
    matched, unmatched = exclusions(papers, entries)
    # Confirm the overlap check on the development source, where LongBench
    # Qasper contexts originate. This also detects failed text normalization.
    dev_path = RAW / "qasper-dev-v0.3.json"
    dev_matches, dev_unmatched = exclusions(read_json(dev_path), entries)
    source["development_crosscheck"] = {"source": dev_path.name, "sha256": digest(dev_path),
        "matched_papers": len(dev_matches), "matched_contexts": len(entries) - len(dev_unmatched),
        "unmatched_contexts": dev_unmatched}
    included, removed = [], []
    for pid in sorted(papers, key=seeded_rank):
        paper = papers[pid]
        ps = paragraphs(paper)
        document = paper_document(paper)
        for question in sorted(paper["qas"], key=lambda q: seeded_rank(q["question_id"])):
            refs = qasper_references(question, ps)
            if not refs:
                continue
            item = {"id": question["question_id"], "paper": pid, "question": question["question"].strip(), "refs": refs,
                    "unanswerable": refs == [{"answer": "unanswerable", "evidence": []}]}
            item["prompt_sha256"] = text_hash("".join(prompt_parts("qasper", item, document)))
            (removed if pid in matched else included).append(item)
    return {"source": QASPER.name, "sha256": digest(QASPER), "source_articles": len(papers),
            "eligible_before_exclusions": len(included) + len(removed),
            "eligible_articles_before_exclusions": len({i["paper"] for i in included + removed}),
            "longbench": source, "exclusion_matching": "NFKC casefold word-normalized abstract (>=20 words), title plus >=1 long paragraph, or >=2 matching full-text paragraphs (>=40 words each)",
            "excluded_articles": matched, "excluded_questions": [{"id": i["id"], "paper": i["paper"]} for i in removed],
            "unmatched_longbench_contexts": unmatched, "items": included,
            "article_count": len({i["paper"] for i in included}), "item_count": len(included),
            "unanswerable_count": sum(i["unanswerable"] for i in included)}


def build_xfund():
    items, sources, excluded = [], {}, []
    for split, path in XFUND.items():
        url = f"https://github.com/doc-analysis/XFUND/releases/download/v1.0/pt.{split}.json"
        expected = PROTOCOL["xfund"]["sha256"] if split == "val" else None
        download(url, path, expected)
        docs = read_json(path)["documents"]
        sources[split] = {"source": path.name, "url": url, "sha256": digest(path), "forms": len(docs)}
        for doc in docs:
            records = [r for r in doc["document"] if r["text"].strip()]
            by_id = {r["id"]: r for r in records}
            counts = Counter(exact(r["text"]) for r in records)
            matches = defaultdict(set)
            for key_id, value_id in {tuple(link) for r in records for link in r["linking"]}:
                if key_id in by_id and value_id in by_id:
                    if by_id[key_id]["label"] == "question" and by_id[value_id]["label"] == "answer":
                        matches[key_id].add(value_id)
            eligible = [r for r in records if len(matches[r["id"]]) == 1 and counts[exact(r["text"])] == 1]
            fields = random.Random(f"{SEED}:{doc['id']}").sample(eligible, len(eligible))
            if not fields:
                # Forms with no eligible field are excluded.
                excluded.append({"id": doc["id"], "split": split, "reason": "no_eligible_fields"})
                continue
            labels = {f"f{i}": r["text"].strip() for i, r in enumerate(fields, 1)}
            gold = {f"f{i}": by_id[next(iter(matches[r["id"]]))]["text"].strip() for i, r in enumerate(fields, 1)}
            item = {"id": doc["id"], "split": split, "labels": labels, "gold": gold}
            item["prompt_sha256"] = text_hash("".join(prompt_parts("xfund", item, transcription(doc))))
            items.append(item)
    items.sort(key=lambda i: seeded_rank(i["id"]))
    return {"sources": sources, "items": items, "excluded_forms": excluded,
            "exclusion_approved_by_author": True, "item_count": len(items),
            "field_count": sum(len(i["gold"]) for i in items)}


def load_documents(manifest):
    if digest(QASPER) != manifest["qasper"]["sha256"]:
        raise ValueError("Qasper source changed after freeze")
    docs = {"qasper": {}, "xfund": {}}
    for pid, paper in read_json(QASPER).items():
        chunks = [f"[{i}] {p}" for i, p in enumerate(paragraphs(paper), 1)]
        offset, spans = 0, {}
        for i, chunk in enumerate(chunks, 1):
            spans[i] = (offset, offset + len(chunk))
            offset += len(chunk) + 2
        docs["qasper"][pid] = {"text": "\n\n".join(chunks), "spans": spans}
    for split, path in XFUND.items():
        if digest(path) != manifest["xfund"]["sources"][split]["sha256"]:
            raise ValueError(f"XFUND {split} source changed after freeze")
        docs["xfund"].update({doc["id"]: {"text": transcription(doc)} for doc in read_json(path)["documents"]})
    for task in docs:
        for item in manifest[task]["items"]:
            document = docs[task][item.get("paper", item["id"])]["text"]
            if text_hash("".join(prompt_parts(task, item, document))) != item["prompt_sha256"]:
                raise ValueError(f"Prompt changed: {task}/{item['id']}")
    return docs


def main():
    q, x = build_qasper(), build_xfund()
    manifest = {"seed": SEED, "qasper": q, "xfund": x, "pilot": {}}
    for task in ("qasper", "xfund"):
        items = manifest[task]["items"]
        if not items or len({i["id"] for i in items}) != len(items):
            raise ValueError(f"Empty or duplicate items: {task}")
        # A common deterministic pilot, drawn before seeing any responses.
        pilot = sorted(items, key=lambda i: seeded_rank("pilot:" + i["id"]))[:5]
        manifest["pilot"][task] = [i["id"] for i in pilot]
    load_documents(manifest)
    frozen = read_json(OUT / "inputs.json")
    # The frozen file names the repository of each source as it was when the items were selected.
    differs = [key for key in manifest if manifest[key] != frozen[key]]
    if differs:
        raise SystemExit(f"Rebuilt items differ from inputs.json: {differs}")
    print(f"Qasper: {q['eligible_before_exclusions']} -> {q['item_count']} questions, "
          f"{q['article_count']} papers; excluded {len(q['excluded_articles'])} papers, {len(q['excluded_questions'])} eligible questions; "
          f"{len(q['unmatched_longbench_contexts'])} unmatched LongBench contexts.")
    print(f"XFUND: {x['item_count']} forms, {x['field_count']} fields.")


if __name__ == "__main__":
    main()
