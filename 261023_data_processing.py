# -*- coding: utf-8 -*-
"""Inspec test 전처리.

기준: tm-textrank_grad_data_processing_KDIS_0330.py의 preprocess_row.
실행: python 261023_data_processing.py
입력: D:/대학원/논문/journal/Inspec_test.csv
출력: D:/대학원/논문/journal/Inspec_test_processed.csv

원본과 같은 문자 정제, 불용어, Stanza 품사/표제어 처리 규칙을 사용한다.
Inspec에는 title 열이 없으므로 abstract와 keywords만 처리하고 Doc_ID를 보존한다.
"""

from pathlib import Path
import gc
import re
import sys
import time

import pandas as pd
import stanza


# ------------------------- 입력 / 출력 설정 -------------------------
INPUT_FILE = Path(r"D:\대학원\논문\journal\Inspec_test.csv")
OUTPUT_FILE = Path(r"D:\대학원\논문\journal\Inspec_test_processed.csv")
MAX_ROWS = None  # None이면 500개 전체. 간단한 점검은 3 등으로 설정.
# --------------------------------------------------------------------

stop_words = {
    "in", "on", "at", "by", "with", "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "to", "from", "up", "down", "in", "out", "off", "over", "under", "again",
    "further", "then", "once", "a", "an", "the", "and", "of", "for", "nor", "but", "or", "so", "yet", "if",
    "while", "where", "when", "how", "why", "that", "which", "who"
}


def preprocess_row(row):
    # 원본의 열별 처리 순서와 연산 순서를 유지한다.
    for column in ["abstract", "title", "keywords"]:
        if column not in row.index:
            continue
        if pd.isna(row[column]):
            row[column] = ""
            continue
        text = str(row[column])

        if column == "abstract":
            allowed_pattern = r"[^A-Za-z0-9\s\.,!\?]"
        elif column == "keywords":
            allowed_pattern = r"[^A-Za-z0-9\s,]"
        else:
            allowed_pattern = r"[^A-Za-z0-9\s]"

        text_cleaned = re.sub(allowed_pattern, "", text)
        text_cleaned = re.sub(r"[\[\]{}()]", "", text_cleaned)
        text_cleaned = re.sub(r"\s+", " ", text_cleaned).strip()
        text_cleaned = text_cleaned.lower()
        text_cleaned = re.sub(r"\d+", "", text_cleaned)

        if column == "abstract":
            segments = text_cleaned.split(",")
            processed_segments = []
            for seg in segments:
                seg = seg.strip()
                if not seg:
                    continue
                doc = nlp(seg)
                tokens = []
                for sent in doc.sentences:
                    for w in sent.words:
                        # 원본의 실제 조건은 NOUN / ADJ만 허용한다.
                        if w.upos in ["NOUN", "ADJ"]:
                            lemma = w.lemma.lower()
                            if (len(lemma) > 3
                                    and lemma not in stop_words
                                    and not any(c.isdigit() for c in lemma)):
                                tokens.append(lemma)
                        elif w.upos == "PUNCT" and w.text in ".!?":
                            tokens.append(w.text)
                if tokens:
                    s = " ".join(tokens)
                    s = re.sub(r"\s+([\.!?])", r"\1", s)
                    processed_segments.append(s)
            row[column] = ", ".join(processed_segments)
        else:
            # 원본과 동일: 정답 키워드와 title에는 Stanza/어간 추출을 하지 않는다.
            row[column] = text_cleaned
    return row


try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError, OSError):
    pass

if not INPUT_FILE.is_file():
    raise FileNotFoundError(f"입력 CSV가 없습니다: {INPUT_FILE}")
if INPUT_FILE.resolve() == OUTPUT_FILE.resolve():
    raise ValueError("원본을 보존하도록 입력과 출력 경로를 다르게 지정하세요.")
if MAX_ROWS is not None and (not isinstance(MAX_ROWS, int) or MAX_ROWS < 1):
    raise ValueError("MAX_ROWS는 None 또는 양의 정수여야 합니다.")

# Inspec 다운로드 CSV는 UTF-8-SIG. 기존 CP949 자료도 읽을 수 있도록 보완.
try:
    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig", dtype={"Doc_ID": str})
except UnicodeDecodeError:
    df = pd.read_csv(INPUT_FILE, encoding="cp949", dtype={"Doc_ID": str})

required_columns = {"abstract", "keywords"}
if not required_columns.issubset(df.columns):
    raise ValueError(f"필수 열이 없습니다: {sorted(required_columns - set(df.columns))}")
if df.empty:
    raise ValueError("입력 CSV에 처리할 문서가 없습니다.")
if MAX_ROWS is not None:
    df = df.head(MAX_ROWS).copy()

print(f"[입력] {INPUT_FILE}", flush=True)
print(f"[문서] {len(df)}개", flush=True)
print("[Stanza] 영어 tokenize,mwt,pos,lemma 모델 로딩 중...", flush=True)

# 원본과 같은 영어 기본 모델 및 CPU 사용. 이미 설치된 모델은 재사용하며,
# 필요한 모델이 없을 때만 Stanza가 다운로드한다.
# 현재 설치된 Stanza 1.10.1 / torch 2.7에서는 전역 torch.load 패치 없이 로딩됨.
nlp = stanza.Pipeline(
    "en",
    processors="tokenize,mwt,pos,lemma",
    tokenize_pretokenized=False,
    use_gpu=False,
    download_method=stanza.DownloadMethod.REUSE_RESOURCES,
    verbose=False,
)

started = time.perf_counter()
processed_rows = []
for number, (_, row) in enumerate(df.iterrows(), start=1):
    processed_rows.append(preprocess_row(row.copy()))
    if number % 25 == 0 or number == len(df):
        print(f"[전처리] {number}/{len(df)}개 완료", flush=True)

df_processed = pd.DataFrame(processed_rows, columns=df.columns).reset_index(drop=True)
if len(df_processed) != len(df):
    raise AssertionError("전처리 전후 문서 수가 일치하지 않습니다.")
if "Doc_ID" in df.columns and df_processed["Doc_ID"].tolist() != df["Doc_ID"].tolist():
    raise AssertionError("전처리 전후 Doc_ID 또는 행 순서가 변경되었습니다.")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df_processed.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
print(f"[저장 완료] {OUTPUT_FILE}", flush=True)
print(f"[결과] {len(df_processed)}행 / {len(df_processed.columns)}열", flush=True)
print(f"[빈 본문] {df_processed['abstract'].eq('').sum()}개 (삭제하지 않고 보존)", flush=True)
print(f"[소요 시간] {time.perf_counter() - started:.1f}초", flush=True)
gc.collect()
