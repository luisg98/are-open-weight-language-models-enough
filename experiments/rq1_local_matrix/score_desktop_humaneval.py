"""Scores the desktop HumanEval+ answers with the scorer of the laptop matrix. Run it on the laptop, with Docker open.

    python3 -B experiments/rq1_local_matrix/score_desktop_humaneval.py

The model's code runs only inside the container of the laptop runs: no network, read-only, no privileges, 2 GB of memory.
It uses the image of those runs when it is still there. Otherwise it builds one from the same pinned base image,
requirements and EvalPlus source, checked against their archived hashes.

Before the desktop answers, it scores again the 164 archived laptop answers of Gemma 4 26B-A4B. All of them must get the
verdict they have in the archive, or nothing is written for the desktop. Answers that time out are scored a second time,
alone, so that running four containers at once cannot cause a failure. It resumes where it stopped.

Needs only Python 3.9 or later and Docker. Writes *_scores.jsonl and scores_summary.json next to the answers.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from rq1.common import CACHE, download, file_hash, read, rows  # noqa: E402
from rq1.sandbox import command  # noqa: E402
from rq1.tasks import extract_code  # noqa: E402

RESULTS = ROOT / "results/rq1_local_matrix"
OUT = RESULTS / "rtx_humaneval_20261228"
LOCK = read(RESULTS / "matrix_parent_v2_protocol.json")["sandbox"]
ARTIFACTS = {k.replace("\\", "/"): v["sha256"] for k, v in read(RESULTS / "datasets.manifest.json")["artifacts"].items()}
SOURCE = read(HERE / "sources.lock.json")["sources"]["evalplus"]
URL = "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz"
ARCHIVE = RESULTS / "rq1_10model_raw_predictions_20261125.tar.gz"
CONTROL = "expansion_v2/predictions/gemma4_26b_a4b__humaneval_plus.jsonl"
MODELS = ("qwen4_35b", "gemma4_26b", "eurollm_22b", "gptoss_20b")
WORKERS = 4


def docker(*args: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, **kwargs)


def problems() -> dict[str, dict]:
    name = "downloads/HumanEvalPlus-v0.1.10.jsonl.gz"
    source = download(URL, CACHE / name, ARTIFACTS[name])
    items = [json.loads(line) for line in gzip.decompress(source.read_bytes()).decode("utf-8").splitlines() if line.strip()]
    assert len(items) == 164
    return {item["task_id"]: dict(item, item_id=item["task_id"]) for item in items}


def evalplus_source(target: Path) -> None:
    """The evalplus package at the pinned commit, every file checked against the archived manifest."""
    archive = download(f"https://codeload.github.com/{SOURCE['repository']}/tar.gz/{SOURCE['revision']}",
                       CACHE / f"archives/evalplus-{SOURCE['revision']}.tar.gz")
    wanted = {k[len("upstream/evalplus/"):]: v for k, v in ARTIFACTS.items() if k.startswith("upstream/evalplus/evalplus/")}
    with tarfile.open(archive) as tf:
        for member in tf:
            path = "/".join(member.name.split("/")[1:])
            if member.isfile() and path in wanted:
                data = tf.extractfile(member).read()
                if hashlib.sha256(data).hexdigest() != wanted.pop(path):
                    raise SystemExit(f"EvalPlus file differs from the archived one: {path}")
                (target / path).parent.mkdir(parents=True, exist_ok=True)
                (target / path).write_bytes(data)
    if wanted:
        raise SystemExit(f"EvalPlus files missing from the archive: {sorted(wanted)[:3]}")


def image() -> tuple[str, str]:
    for path, key in (("evaluate_one.py", "worker_sha256"), ("requirements.lock", "requirements_sha256")):
        if file_hash(HERE / "sandbox" / path) != LOCK[key]:
            raise SystemExit(f"{path} differs from the one of the laptop runs")
    if docker("image", "inspect", LOCK["image_id"]).returncode == 0:
        return LOCK["image_id"], "image of the laptop runs"
    tag = "rq1-evalplus:rebuilt"
    if docker("image", "inspect", tag).returncode:
        print("The image of the laptop runs is gone; building it again from the pinned sources.", flush=True)
        with tempfile.TemporaryDirectory() as folder:
            context = Path(folder)
            evalplus_source(context)
            for name in ("evaluate_one.py", "requirements.lock"):
                shutil.copy(HERE / "sandbox" / name, context / name)
            # Same steps as rq1/sandbox.py.
            (context / "Dockerfile").write_text("\n".join([
                f"FROM {LOCK['base_digest']}",
                "COPY requirements.lock /opt/requirements.lock",
                "RUN pip install --no-cache-dir --require-hashes -r /opt/requirements.lock",
                "COPY evalplus /opt/evalplus",
                "COPY evaluate_one.py /opt/evaluate_one.py",
                "USER 65534:65534",
                "WORKDIR /tmp",
                'ENTRYPOINT ["python", "-I", "/opt/evaluate_one.py"]', ""]), encoding="utf-8")
            subprocess.run(["docker", "build", "-t", tag, str(context)], check=True)
    return docker("image", "inspect", "--format", "{{.Id}}", tag, check=True).stdout.strip(), "rebuilt from pinned sources"


def run_one(image_id: str, item: dict, code: str) -> dict:
    name = "rq1-" + uuid.uuid4().hex
    try:
        p = subprocess.run(command(image_id, name), input=json.dumps({"item": item, "code": code}),
                           capture_output=True, text=True, timeout=600)
        if p.returncode:
            raise RuntimeError("The scorer failed: " + p.stderr[-1500:])
        return json.loads(p.stdout.splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {"score": 0.0, "base": 0.0, "plus": 0.0, "base_status": "timeout", "plus_status": "timeout",
                "local_watchdog_timeout": True}
    finally:
        docker("rm", "-f", name)


def score(image_id: str, items: dict, answers: list[tuple[str, str]], path: Path) -> list[dict]:
    done = {r["item_id"]: r for r in rows(path)} if path.exists() else {}
    todo = [(i, a) for i, a in answers if i not in done]

    def keep(item_id: str, answer: str, result: dict, attempts: int) -> None:
        done[item_id] = {"item_id": item_id, "answer_sha256": hashlib.sha256(answer.encode("utf-8")).hexdigest(),
                         "attempts": attempts, **result}
        with path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(done[item_id]) + "\n")

    again = []
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(run_one, image_id, items[i], extract_code(a)): (i, a) for i, a in todo}
        for number, job in enumerate(as_completed(jobs), 1):
            item_id, answer = jobs[job]
            result = job.result()
            if "timeout" in (result.get("base_status"), result.get("plus_status")):
                again.append((item_id, answer))
            else:
                keep(item_id, answer, result, 1)
            if number % 40 == 0:
                print(f"  {path.stem}: {number}/{len(todo)}", flush=True)
    for item_id, answer in again:
        keep(item_id, answer, run_one(image_id, items[item_id], extract_code(answer)), 2)
    for item_id, answer in answers:
        assert done[item_id]["answer_sha256"] == hashlib.sha256(answer.encode("utf-8")).hexdigest(), item_id
    return [done[i] for i, _ in answers]


def main() -> None:
    if shutil.which("docker") is None or docker("info").returncode:
        raise SystemExit("Docker is not running. Open Docker Desktop and run this again.")
    protocol = read(OUT / "protocol.json")
    answers = {}
    for key in MODELS:
        records = rows(OUT / f"{key}_predictions.jsonl")
        if [r["item_id"] for r in records] != protocol["items"]:
            raise SystemExit(f"{key}: the 164 answers are not complete")
        answers[key] = [(r["item_id"], r["response"]) for r in records]
    items = problems()
    image_id, origin = image()
    print(f"Container: {origin}.", flush=True)

    with tarfile.open(ARCHIVE) as tf:
        archived = [json.loads(line) for line in tf.extractfile(CONTROL).read().decode("utf-8").splitlines() if line.strip()]
    print("Control: the archived laptop answers of Gemma 4 26B-A4B.", flush=True)
    again = score(image_id, items, [(r["item_id"], r["raw_response"]) for r in archived], OUT / "control_scores.jsonl")
    changed = [a["item_id"] for a, b in zip(again, archived) if a["score"] != b["score"]]
    print(f"  {len(archived) - len(changed)}/{len(archived)} answers get the archived verdict.", flush=True)
    if changed:
        raise SystemExit(f"The scorer does not reproduce the laptop scores ({', '.join(changed)}). Nothing else was scored.")

    summary = {"container": origin, "image_id": image_id, "control_reproduced": f"{len(archived)}/{len(archived)}",
               "docker": docker("version", "--format", "{{.Server.Version}}").stdout.strip(), "models": {}}
    for key in MODELS:
        result = score(image_id, items, answers[key], OUT / f"{key}_scores.jsonl")
        solved = sum(r["score"] for r in result)
        summary["models"][key] = {"items": len(result), "solved": int(solved), "percent": round(100 * solved / len(result), 1),
                                  "base_tests_percent": round(100 * sum(r["base"] for r in result) / len(result), 1),
                                  "timeouts": sum("timeout" in (r.get("base_status"), r.get("plus_status")) for r in result)}
        print(f"{key}: {int(solved)}/{len(result)} solved ({summary['models'][key]['percent']}%)", flush=True)
    (OUT / "scores_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Done. Results in {OUT}")


if __name__ == "__main__":
    main()
