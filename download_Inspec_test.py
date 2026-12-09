# -*- coding: utf-8 -*-
"""Inspec test 500개와 해당 split의 reference JSON을 버전 고정하여 저장."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

sys.stdout.reconfigure(encoding="utf-8")
DESTINATION = Path(__file__).resolve().parent / "Inspec_test"
API = "https://api.github.com/repos/boudinfl/ake-datasets"
REPO = "https://github.com/boudinfl/ake-datasets"
HEADERS = {"User-Agent": "Inspec-test-research-download", "Accept": "application/vnd.github+json"}


def fetch(url):
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def download(entry):
    payload = fetch(entry["url"])
    blob_sha = hashlib.sha1(b"blob " + str(len(payload)).encode("ascii") + b"\0" + payload).hexdigest()
    if blob_sha != entry["git_blob_sha1"]:
        raise ValueError(f"Git blob hash mismatch: {entry['relative_path']}")
    path = DESTINATION / entry["relative_path"]
    if path.exists() and path.read_bytes() != payload:
        raise FileExistsError(f"기존 파일 내용이 다릅니다. 덮어쓰지 않습니다: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {**entry, "size_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


commit = json.loads(fetch(API + "/commits/master"))["sha"]
raw_root = f"https://raw.githubusercontent.com/boudinfl/ake-datasets/{commit}/"
entries = []
for source_directory, relative_directory in [
    ("datasets/Inspec/test", "test"),
    ("datasets/Inspec/references", "references"),
]:
    listing = json.loads(fetch(API + "/contents/" + source_directory + "?ref=" + commit))
    for item in listing:
        if item["type"] != "file":
            continue
        if relative_directory == "references" and not item["name"].startswith("test."):
            continue
        entries.append({"relative_path": relative_directory + "/" + item["name"],
                        "repository_path": item["path"], "git_blob_sha1": item["sha"],
                        "url": raw_root + urllib.parse.quote(item["path"], safe="/")})
for source_path, relative_path in [("datasets/Inspec/README.md", "SOURCE_README.md"),
                                   ("README.md", "REPOSITORY_README.md"),
                                   ("LICENSE", "REPOSITORY_LICENSE")]:
    item = json.loads(fetch(API + "/contents/" + source_path + "?ref=" + commit))
    entries.append({"relative_path": relative_path, "repository_path": source_path,
                    "git_blob_sha1": item["sha"],
                    "url": raw_root + urllib.parse.quote(source_path, safe="/")})

documents = [entry for entry in entries if entry["relative_path"].startswith("test/")]
if len(documents) != 500:
    raise ValueError(f"Expected 500 test documents, received {len(documents)}")
if not any(entry["relative_path"].startswith("references/") for entry in entries):
    raise ValueError("Test reference JSON not found")

DESTINATION.mkdir(parents=True, exist_ok=True)
if (DESTINATION / "download_manifest.json").exists():
    raise FileExistsError("이 폴더에는 이미 다운로드 manifest가 있습니다. 기존 버전을 유지합니다.")
print(f"[Source] {REPO} @ {commit}", flush=True)
print(f"[Download] {len(documents)} XML documents, {len(entries) - len(documents)} supporting files", flush=True)
completed = []
with ThreadPoolExecutor(max_workers=8) as executor:
    futures = [executor.submit(download, entry) for entry in entries]
    for future in as_completed(futures):
        completed.append(future.result())
        if len(completed) % 50 == 0:
            print(f"  {len(completed)}/{len(entries)}", flush=True)

document_ids = set()
sentence_count = 0
token_count = 0
for entry in documents:
    path = DESTINATION / entry["relative_path"]
    root = ET.parse(path).getroot()
    document_ids.add(path.stem)
    sentences = root.findall(".//sentences/sentence")
    if not sentences:
        raise ValueError(f"No sentences in {path}")
    sentence_count += len(sentences)
    token_count += len(root.findall(".//tokens/token"))
reference_checks = []
for entry in entries:
    if not entry["relative_path"].startswith("references/"):
        continue
    references = json.loads((DESTINATION / entry["relative_path"]).read_text(encoding="utf-8"))
    if set(references) != document_ids:
        raise ValueError(f"Reference IDs do not match all 500 XML IDs: {entry['relative_path']}")
    if any(not phrases for phrases in references.values()):
        raise ValueError(f"Empty reference list: {entry['relative_path']}")
    reference_checks.append({"file": entry["relative_path"], "documents": len(references)})

manifest = {"source_repository": REPO, "commit_sha": commit,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "split": "test",
            "document_count": len(documents), "sentence_count": sentence_count, "token_count": token_count,
            "preprocessing": "Upstream Stanford CoreNLP XML; no local document/reference modifications",
            "references_verified": reference_checks,
            "files": sorted(completed, key=lambda entry: entry["relative_path"])}
(DESTINATION / "download_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
(DESTINATION / "README_KO.md").write_text(
    "# Inspec test 다운로드\n\n"
    "- test/: Inspec 평가 문서 500개의 원본 배포 XML.\n"
    "- references/: test split에 대응하는 원본 정답 JSON. 파일명의 contr는 통제어, uncontr는 비통제어이다.\n"
    "- stem이 있는 정답 파일은 upstream에서 Porter stemming한 버전이다.\n"
    "- download_manifest.json: 출처 commit, 파일 URL, Git blob SHA-1 및 SHA-256, 검증 결과.\n"
    "- SOURCE_README.md: Inspec 배포본 설명 및 Hulth2003 원천 자료 링크.\n"
    "- REPOSITORY_README.md / REPOSITORY_LICENSE: 저장소 설명 및 라이선스 원문.\n\n"
    f"출처: {REPO}/tree/{commit}/datasets/Inspec\n\n"
    "본문과 정답을 수정하지 않고 저장했다. train/dev는 다운로드하지 않았다.\n"
    "키프레이즈 추출에는 비통제어(uncontr) 정답을 우선 검토한다.\n"
    "현재 DERank 스크립트의 CSV 입력에 연결하려면 XML의 문장 경계와 정답 구를 보존하여 변환해야 한다.\n"
    "저장소 라이선스와 원천 자료의 이용 조건은 각각 확인해야 한다.\n", encoding="utf-8")
print(f"[Verified] {len(documents)} XML, {len(reference_checks)} reference files, all document IDs match", flush=True)
print(f"[Saved] {DESTINATION}", flush=True)
