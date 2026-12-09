# -*- coding: utf-8 -*-
"""261023 Stanza 전처리·단어 순위를 보존하는 토큰 실험 자료 준비."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import pandas as pd
from nltk.stem import PorterStemmer
BASE_DIR = Path(r"D:\대학원\논문\journal")
RAW_CSV = BASE_DIR / "Inspec_test.csv"
LEGACY_CSV = BASE_DIR / "Inspec_test_processed.csv"
FULL_FILE = BASE_DIR / "261025_Inspec_prepared.jsonl"
COHORT_FILE = BASE_DIR / "261025_Inspec_prepared_min15.jsonl"
SELECTION_FILE = BASE_DIR / "261025_Inspec_min15_selection.csv"
AUDIT_FILE = BASE_DIR / "261025_Inspec_preparation.xlsx"
RULE_VERSION = "261023-stanza-exact-position-v1"
SCHEMA = "261025-token-stanza-v2"
MIN_CANDIDATES = 15
STOP_WORDS = {"in","on","at","by","with","about","against","between","into","through","during","before",
"after","above","below","to","from","up","down","out","off","over","under","again","further","then","once",
"a","an","the","and","of","for","nor","but","or","so","yet","if","while","where","when","how","why","that","which","who"}
PTB = {"-LRB-":"(","-RRB-":")","-LSB-":"[","-RSB-":"]","-LCB-":"{","-RCB-":"}",chr(96)*2:'"',"''":'"'}
stemmer = PorterStemmer()

def digest(value):
    return hashlib.sha256(value).hexdigest()

def cleaned_with_offsets(raw):
    pairs = []
    for i, char in enumerate(raw):
        if not re.fullmatch(r"[A-Za-z0-9\s.,!?]", char):
            continue
        if char.isspace():
            if not pairs or pairs[-1][0] == " ":
                continue
            pairs.append((" ", i))
        else:
            pairs.append((char.lower(), i))
    if pairs and pairs[-1][0] == " ":
        pairs.pop()
    pairs = [(c, i) for c, i in pairs if not c.isdigit()]
    return "".join(c for c, _ in pairs), [i for _, i in pairs]

def xml_source_map(path):
    root = ET.fromstring(path.read_bytes())
    pieces, char_positions, sentence_of_position = [], [], {}
    position = 0
    for sid, sentence in enumerate(root.findall(".//sentences/sentence"), start=1):
        if pieces:
            pieces.append("\n")
            char_positions.append(0)
        previous_end = None
        for index, token in enumerate(sentence.findall("tokens/token")):
            position += 1
            sentence_of_position[position] = sid
            word = token.findtext("word", "")
            word = PTB.get(word, word)
            begin, end = int(token.findtext("CharacterOffsetBegin")), int(token.findtext("CharacterOffsetEnd"))
            if index and begin > previous_end:
                pieces.append(" ")
                char_positions.append(0)
            pieces.append(word)
            char_positions.extend([position] * len(word))
            previous_end = end
    text = "".join(pieces)
    assert len(text) == len(char_positions)
    return text, char_positions, sentence_of_position


def annotate_document(row, expected, nlp):
    doc_id, raw = str(row.Doc_ID), str(row.abstract)
    reconstructed, raw_positions, source_sentences = xml_source_map(BASE_DIR / "Inspec_test" / "test" / f"{doc_id}.xml")
    if reconstructed != raw:
        raise ValueError(f"{doc_id}: XML과 원본 CSV 문자열이 다릅니다.")
    cleaned, offset_map = cleaned_with_offsets(raw)
    segment_outputs, annotations, phrase_candidates = [], [], {}
    stanza_sid = 0
    for match in re.finditer(r"[^,]+", cleaned):
        segment = match.group()
        left_trim = len(segment) - len(segment.lstrip())
        segment = segment.strip()
        if not segment:
            continue
        base = match.start() + left_trim
        parsed = nlp(segment)
        output_words = []
        for sentence in parsed.sentences:
            stanza_sid += 1
            sentence_words = []
            for token in sentence.tokens:
                for word in token.words:
                    lemma = (word.lemma or word.text).lower()
                    keep = (word.upos in {"NOUN", "ADJ"} and len(lemma) > 3
                            and lemma not in STOP_WORDS and not any(c.isdigit() for c in lemma))
                    start = word.start_char if word.start_char is not None else token.start_char
                    end = word.end_char if word.end_char is not None else token.end_char
                    indices = offset_map[base + start:base + end]
                    origin = sorted({raw_positions[i] for i in indices if raw_positions[i]})
                    if not origin:
                        raise ValueError(f"{doc_id}: 원문 위치 없는 Stanza 단어: {word.text}")
                    raw_start, raw_end = min(indices), max(indices) + 1
                    item = {"annotation_index": len(annotations)+1, "position": origin[0],
                            "original_end_position": origin[-1], "source_positions": origin,
                            "sentence_id": source_sentences[origin[0]], "stanza_sentence_id": stanza_sid,
                            "word": word.text, "surface": raw[raw_start:raw_end],
                            "lemma": lemma, "pos": word.upos, "coarse_pos": word.upos, "selected": keep,
                            "char_begin": raw_start, "char_end": raw_end,
                            "graph_terms": re.findall(r"\b\w+\b", lemma) if keep else []}
                    annotations.append(item)
                    sentence_words.append(item)
                    if keep:
                        output_words.append(lemma)
                    elif word.upos == "PUNCT" and word.text in ".!?":
                        output_words.append(word.text)
            # 내부 MultipartiteRank 후보만 생성한다. 구 단위 평가는 하지 않는다.
            cursor = 0
            while cursor < len(sentence_words):
                first = cursor
                while cursor < len(sentence_words) and sentence_words[cursor]["selected"] and sentence_words[cursor]["pos"] == "ADJ":
                    cursor += 1
                noun_start = cursor
                while cursor < len(sentence_words) and sentence_words[cursor]["selected"] and sentence_words[cursor]["pos"] == "NOUN":
                    cursor += 1
                if cursor == noun_start:
                    cursor = max(cursor, first+1)
                    continue
                span = sentence_words[first:cursor]
                if not (1 <= len(span) <= 3) or len({t["sentence_id"] for t in span}) != 1:
                    continue
                if any(b["position"] > a["original_end_position"]+1 for a,b in zip(span,span[1:])):
                    continue
                terms = [v for t in span for v in t["graph_terms"]]
                key = " ".join(stemmer.stem(t) for t in terms)
                if not key:
                    continue
                surface = raw[span[0]["char_begin"]:span[-1]["char_end"]]
                occurrence = {"start": span[0]["position"], "end": span[-1]["original_end_position"],
                              "sentence_id": span[0]["sentence_id"], "surface": surface, "node_tokens": terms}
                if key not in phrase_candidates:
                    phrase_candidates[key] = {"key": key, "surface": surface, "first_position": span[0]["position"],
                                              "node_tokens": terms, "word_count": len(span), "occurrences": []}
                phrase_candidates[key]["occurrences"].append(occurrence)
        if output_words:
            segment_outputs.append(re.sub(r"\s+([.!?])", r"\1", " ".join(output_words)))
    reproduced = ", ".join(segment_outputs)
    if reproduced != str(expected.abstract):
        raise ValueError(f"{doc_id}: Stanza 출력과 기존 CSV 불일치. 원본을 보존하고 중단합니다.")
    text = str(expected.abstract)
    words = re.findall(r"\b\w+\b", text.lower())
    if {v for t in annotations for v in t["graph_terms"]} != set(words):
        raise ValueError(f"{doc_id}: Stanza 위치 주석과 기존 그래프 어휘 불일치")
    positions, candidates = defaultdict(list), {}
    for i, word in enumerate(words):
        positions[word].append(i)
        key = stemmer.stem(word)
        candidates.setdefault(key, {"key": key, "surface": word, "first_position": i,
                                   "node_tokens": [word], "word_count": 1, "occurrences": []})
        candidates[key]["occurrences"].append(i)
    parts = text.splitlines() if "\n" in text else text.split(".")
    sentences = [{"sentence_id": i, "text": s.strip(), "filtered": s.strip()}
                 for i,s in enumerate(parts) if s.strip()]
    gold = sorted({stemmer.stem(w) for w in re.findall(r"\w+", str(expected.keywords).lower())})
    return {"record_type": "document", "doc_id": doc_id, "legacy_abstract": text,
            "legacy_keywords": str(expected.keywords), "legacy_tokens": words, "legacy_positions": dict(positions),
            "tokens": annotations, "sentences": sentences, "candidates": list(candidates.values()),
            "gold_tokens": gold, "phrase_candidates": sorted(phrase_candidates.values(),key=lambda c:(c["first_position"],c["key"]))}


def write_jsonl(path, meta, docs):
    temp = path.with_suffix(".tmp.jsonl")
    temp.write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in [meta]+docs)+"\n",encoding="utf-8")
    temp.replace(path)

def main():
    raw_sha, legacy_sha = digest(RAW_CSV.read_bytes()), digest(LEGACY_CSV.read_bytes())
    raw = pd.read_csv(RAW_CSV,encoding="utf-8-sig",dtype={"Doc_ID":str}).fillna("")
    legacy = pd.read_csv(LEGACY_CSV,encoding="utf-8-sig",dtype={"Doc_ID":str}).fillna("")
    if len(raw)!=500 or raw.Doc_ID.tolist()!=legacy.Doc_ID.tolist() or not raw.Doc_ID.is_unique:
        raise ValueError("원본과 Stanza CSV의 문서 ID/500문서 조건 불일치")
    docs = None
    if FULL_FILE.is_file():
        cached=[json.loads(s) for s in FULL_FILE.read_text(encoding="utf-8").splitlines() if s.strip()]
        cm=cached[0]
        if (cm.get("schema_version")==SCHEMA and cm.get("annotation_rule_version")==RULE_VERSION
                and cm.get("raw_csv_sha256")==raw_sha and cm.get("legacy_csv_sha256")==legacy_sha and len(cached)==501):
            docs=cached[1:]
            print("[캐시] 기존 CSV와 일치하는 Stanza 위치 주석 재사용",flush=True)
    if docs is None:
        import stanza
        print("[Stanza] 기존 tokenize,mwt,pos,lemma CPU 설정 로딩",flush=True)
        nlp=stanza.Pipeline("en",processors="tokenize,mwt,pos,lemma",tokenize_pretokenized=False,
                           use_gpu=False,download_method=stanza.DownloadMethod.REUSE_RESOURCES,verbose=False)
        docs=[]
        for i in range(len(raw)):
            docs.append(annotate_document(raw.iloc[i],legacy.iloc[i],nlp))
            if (i+1)%25==0:
                print(f"[Stanza 재현/위치] {i+1}/500: 기존 CSV와 정확히 일치",flush=True)
    for i,d in enumerate(docs):
        if d["doc_id"]!=legacy.iloc[i].Doc_ID or d["legacy_abstract"]!=legacy.iloc[i].abstract:
            raise ValueError("캐시의 기존 전처리 문자열 불일치")
    manifest=json.loads((BASE_DIR/"Inspec_test/download_manifest.json").read_text(encoding="utf-8"))
    meta={"record_type":"metadata","schema_version":SCHEMA,"annotation_rule_version":RULE_VERSION,
          "documents":500,"annotation":"Exact 261023 Stanza preprocess_row; every abstract verified against legacy CSV",
          "raw_csv_file":str(RAW_CSV),"raw_csv_sha256":raw_sha,
          "legacy_csv_file":str(LEGACY_CSV),"legacy_csv_sha256":legacy_sha,
          "source_sha256":digest(RAW_CSV.read_bytes()+LEGACY_CSV.read_bytes()),
          "source_commit":manifest["commit_sha"],"legacy_preprocessing_exact_match_documents":len(docs),
          "network_sentence_rule":"Exact legacy splitlines if newline exists, else split('.'); nonempty stripped parts",
          "pos_filter":"Stanza NOUN/ADJ only, excludes PROPN; lemma length>3, original stopwords, no digits",
          "positions":"Original XML positions via exact character mapping; ranking ties use legacy filtered positions",
          "evaluation_unit":"token","gold_rule":"Unique Porter stems of legacy cleaned keywords",
          "selection_min_candidates":MIN_CANDIDATES,
          "selection_rule":"At least 2 legacy sentences and at least 15 unique one-pass Porter candidate tokens",
          "normalization":"One Porter pass; MGRank stem nodes not stemmed a second time",
          "phrase_candidates_note":"Internal MultipartiteRank only; no phrase F1",
          "script_sha256":digest(Path(__file__).read_bytes()),"created_utc":datetime.now(timezone.utc).isoformat()}
    write_jsonl(FULL_FILE,meta,docs)
    selected,selection_rows=[],[]
    for d in docs:
        enough_s=len(d["sentences"])>=2
        enough_t=len(d["candidates"])>=MIN_CANDIDATES
        included=enough_s and enough_t
        reason="included" if included else ("fewer_than_two_legacy_sentences" if not enough_s else "fewer_than_15_unique_candidate_tokens")
        selection_rows.append({"Doc_ID":d["doc_id"],"Legacy_Sentences":len(d["sentences"]),"Candidate_K":len(d["candidates"]),
                               "Minimum_Candidates":MIN_CANDIDATES,"Included":included,"Reason":reason})
        if included:selected.append(d)
    ids=[d["doc_id"] for d in selected]
    cm={**meta,"documents":len(selected),"source_documents":len(docs),"excluded_documents":len(docs)-len(selected),
        "source_prepared_file":str(FULL_FILE),"source_prepared_sha256":digest(FULL_FILE.read_bytes()),
        "selected_doc_ids":ids,"selected_doc_ids_sha256":digest(json.dumps(ids,separators=(",",":")).encode("utf-8"))}
    write_jsonl(COHORT_FILE,cm,selected)
    selection=pd.DataFrame(selection_rows)
    selection.to_csv(SELECTION_FILE,index=False,encoding="utf-8-sig")
    token_rows=[{"Doc_ID":d["doc_id"],**t,"source_positions":json.dumps(t["source_positions"]),
                 "graph_terms":json.dumps(t["graph_terms"],ensure_ascii=False)} for d in docs for t in d["tokens"]]
    document_rows=[{"Doc_ID":d["doc_id"],"Legacy_Sentences":len(d["sentences"]),"Candidate_Tokens":len(d["candidates"]),
                    "Gold_Tokens":len(d["gold_tokens"]),"Legacy_Abstract":d["legacy_abstract"],"Legacy_Keywords":d["legacy_keywords"]} for d in docs]
    with pd.ExcelWriter(AUDIT_FILE,engine="openpyxl") as writer:
        pd.DataFrame(document_rows).to_excel(writer,sheet_name="Documents",index=False)
        pd.DataFrame(token_rows).to_excel(writer,sheet_name="Stanza_Tokens",index=False)
        selection.to_excel(writer,sheet_name="Cohort_Selection",index=False)
        pd.DataFrame([{"Setting":k,"Value":json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v}
                      for k,v in cm.items()]).to_excel(writer,sheet_name="Run_Config",index=False)
        for ws in writer.sheets.values():
            ws.freeze_panes="A2";ws.auto_filter.ref=ws.dimensions
    print(f"[완료] Stanza 500문서 재현, 공통 토큰 평가 {len(selected)}문서, 제외 {len(docs)-len(selected)}문서",flush=True)

if __name__=="__main__":
    if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf-8",errors="replace")
    main()
