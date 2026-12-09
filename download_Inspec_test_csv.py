# -*- coding: utf-8 -*-
"""Inspec test 500개를 인터넷에서 다운로드하여 Inspec_test.csv로 저장.

실행: python download_Inspec_test_csv.py
Python 기본 라이브러리만 사용. pandas, Jupyter, 작업 공간 설정 불필요.
"""

import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET


OUTPUT_PATH = Path(r"D:\대학원\논문\journal\Inspec_test.csv")
# 공개 Inspec 배포본의 버전을 고정. 비통제어(uncontrolled) 정답 사용.
SOURCE_VERSION = "0395f120f8505405dc6f8fc04eefffabfd920918"
SOURCE_URL = (
    "https://raw.githubusercontent.com/boudinfl/ake-datasets/"
    + SOURCE_VERSION + "/datasets/Inspec/"
)


def download(url):
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Inspec-test-CSV-download"})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except Exception:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def download_document(doc_id, keyword_groups):
    xml_data = download(SOURCE_URL + "test/" + doc_id + ".xml")
    root = ET.fromstring(xml_data)
    sentences = []
    replacements = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]",
                    "-LCB-": "{", "-RCB-": "}", "``": '"', "''": '"'}
    for sentence in root.findall(".//sentences/sentence"):
        pieces = []
        previous_end = None
        for token in sentence.findall("tokens/token"):
            word = token.findtext("word", "")
            begin = token.findtext("CharacterOffsetBegin")
            end = token.findtext("CharacterOffsetEnd")
            if pieces:
                gap = int(begin) - previous_end if begin is not None and previous_end is not None else 1
                pieces.append(" " if gap > 0 else "")
            pieces.append(replacements.get(word, word))
            previous_end = int(end) if end is not None else None
        if pieces:
            sentences.append("".join(pieces))
    if not sentences:
        raise ValueError(f"문서 {doc_id}: 본문이 비어 있습니다.")
    return {
        "Doc_ID": doc_id,
        # 제목/초록 구분 없이 XML의 모든 문장을 포함. 문장 경계는 줄바꿈.
        "abstract": "\n".join(sentences),
        "keywords": ", ".join(phrase for group in keyword_groups for phrase in group),
    }


def main():
    print("Inspec test 다운로드 시작: 500개 문서 + 비통제어 정답", flush=True)
    references = json.loads(download(SOURCE_URL + "references/test.uncontr.json").decode("utf-8"))
    if len(references) != 500:
        raise ValueError(f"정답 문서 수가 500개가 아닙니다: {len(references)}")
    doc_ids = sorted(references, key=int)
    rows_by_id = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(download_document, doc_id, references[doc_id]): doc_id
                   for doc_id in doc_ids}
        for future in as_completed(futures):
            row = future.result()
            rows_by_id[row["Doc_ID"]] = row
            if len(rows_by_id) % 50 == 0:
                print(f"  {len(rows_by_id)} / 500개 완료", flush=True)

    # 모두 다운로드된 뒤 CSV 하나만 저장. 기존 XML 폴더는 사용하지 않음.
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=["Doc_ID", "abstract", "keywords"])
    writer.writeheader()
    writer.writerows(rows_by_id[doc_id] for doc_id in doc_ids)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(buffer.getvalue(), encoding="utf-8-sig", newline="")
    print(f"저장 완료: {OUTPUT_PATH}", flush=True)
    print("500행 / 3열: Doc_ID, abstract, keywords", flush=True)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError, OSError):
        pass
    main()
