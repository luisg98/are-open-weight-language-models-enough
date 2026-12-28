"""Download the public datasets that this repository does not redistribute.

    python download_data.py                 # everything (about 40 MB)
    python download_data.py --only exams    # National Exams PT only

  exams    National Exams PT, 6643 questions (Hugging Face, ai-lugon/exames-nacionais-ptpt)
  qasper   Qasper v0.3, scientific papers with questions (Allen Institute for AI, CC BY 4.0)
  xfund    XFUND v1.0, Portuguese forms (CC BY-NC-SA 4.0)
  nltk     the Punkt tables with which NLTK splits sentences, used to score IFEval

Files go to data/external/. Each one is pinned to a fixed version and checked against the SHA-256 of the copy
used in the study. Files already there are only checked. Python standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import tarfile
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

EXTERNAL = Path(__file__).resolve().parent / "data/external"
EXAMS = "https://huggingface.co/datasets/ai-lugon/exames-nacionais-ptpt/resolve/3ca7733ccf5466298b7e5172d2a692b85325c48a/data/test.jsonl"
QASPER = "https://qasper-dataset.s3.us-west-2.amazonaws.com/"
XFUND = "https://github.com/doc-analysis/XFUND/releases/download/v1.0/"
NLTK = "https://raw.githubusercontent.com/nltk/nltk_data/4f15a3d89eefe9748ec1c05be495d91289197155/packages/tokenizers/punkt_tab.zip"
# dataset, saved as, address, member of the archive, SHA-256 of the saved file
FILES = [
    ("exams", "national_exams_pt/test.jsonl", EXAMS, None, "59cb06a0e9473e4f28cb93f857926001d8fb87aac5987bd4c70c5b8713d88794"),
    ("qasper", "qasper-test-v0.3.json", QASPER + "qasper-test-and-evaluator-v0.3.tgz", "qasper-test-v0.3.json", "6e29ad410e6e39aa1936017fb965b30a20eb2e7751997f55b97c9d281aa884e5"),
    ("qasper", "qasper-dev-v0.3.json", QASPER + "qasper-train-dev-v0.3.tgz", "qasper-dev-v0.3.json", "2ae7ee62a65b1c4225791c70de80c2aad4e8998cf1fd4f09a53103db4f21af93"),
    ("qasper", "qasper-train-v0.3.json", QASPER + "qasper-train-dev-v0.3.tgz", "qasper-train-v0.3.json", "9458bfe76074a8fa8d1685af02bcc73537aa6d338ad20591dfaff1946bc88bf4"),
    ("xfund", "xfund-pt-v1.0-train.json", XFUND + "pt.train.json", None, "fa5c0f1f1b0e1bb7f4c7b47207fc98ed1d0ba136f3ae0db077315b883ef6a0c2"),
    ("xfund", "xfund-pt-v1.0-val.json", XFUND + "pt.val.json", None, "10fd07ef1d9f66b0d72e55cb329a0172eee408d62e6f1dd271e1ff1a95a06c7b"),
    ("nltk", "nltk_data/tokenizers/punkt_tab.zip", NLTK, None, "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"),
]


def fetch(url: str, archives: dict[str, bytes]) -> bytes:
    if url not in archives:
        print(f"  downloading {url}", flush=True)
        with urlopen(Request(url, headers={"User-Agent": "python-urllib"}), timeout=120) as response:
            archives[url] = response.read()
    return archives[url]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=("exams", "qasper", "xfund", "nltk"), help="download one dataset")
    args = parser.parse_args()
    archives: dict[str, bytes] = {}
    failed = 0
    for dataset, name, url, member, expected in FILES:
        if args.only and dataset != args.only:
            continue
        path = EXTERNAL / name
        try:
            if path.exists():
                data = path.read_bytes()
            else:
                data = fetch(url, archives)
                if member:
                    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                        data = archive.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("SHA-256 differs from the copy used in the study")
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            if path.suffix == ".zip":
                zipfile.ZipFile(path).extractall(path.parent)
            print(f"OK    data/external/{name}")
        except (OSError, KeyError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
            failed += 1
            print(f"FAIL  data/external/{name}: {error}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
