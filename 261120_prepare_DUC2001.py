# -*- coding: utf-8 -*-
"""[DUC-2001] Download pinned XML + author references; exact 261023 Stanza preprocessing and original positions.
Run this file in VS Code (Run Python File). No Jupyter or workspace setup is required.
Outputs: original XML, CSV, processed XLSX, position annotations and common min15 cohort.
"""
import os
for _name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(_name,"1")
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib,json,math,re,sys,time,urllib.request,urllib.parse
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
BASE_DIR=Path(__file__).resolve().parent
DATASET="DUC2001"   # 로컬 이름
REMOTE="DUC-2001"   # ake-datasets 폴더 이름
SOURCE_VERSION="0395f120f8505405dc6f8fc04eefffabfd920918"
EXPECTED_DOCUMENTS=308
DATA_DIR=BASE_DIR/f"{DATASET}_test"
RAW_CSV=BASE_DIR/f"{DATASET}_test.csv"
LEGACY_CSV=BASE_DIR/f"{DATASET}_test_processed.csv"
FULL_FILE=BASE_DIR/f"261120_{DATASET}_prepared.jsonl"
COHORT_FILE=BASE_DIR/f"261120_{DATASET}_prepared_min15.jsonl"
SELECTION_FILE=BASE_DIR/f"261120_{DATASET}_min15_selection.csv"
XLSX_FILE=BASE_DIR/f"{DATASET}_test_processed.xlsx"
API="https://api.github.com/repos/boudinfl/ake-datasets"
RAW_ROOT=f"https://raw.githubusercontent.com/boudinfl/ake-datasets/{SOURCE_VERSION}/"
STOP_WORDS={"in","on","at","by","with","about","against","between","into","through","during","before",
"after","above","below","to","from","up","down","out","off","over","under","again","further","then","once",
"a","an","the","and","of","for","nor","but","or","so","yet","if","while","where","when","how","why","that","which","who"}
stop_words=STOP_WORDS
PTB={"-LRB-":"(","-RRB-":")","-LSB-":"[","-RSB-":"]","-LCB-":"{","-RCB-":"}",chr(96)*2:'"',"''":'"'}
stemmer=PorterStemmer()

def fetch(url):
    for attempt in range(4):
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"DERank-independent-evaluation","Accept":"application/vnd.github+json"})
            with urllib.request.urlopen(req,timeout=45) as response:return response.read()
        except Exception:
            if attempt==3:raise
            time.sleep(2**attempt)

def download_source():
    manifest_path=DATA_DIR/"download_manifest.json"
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["commit_sha"]!=SOURCE_VERSION:raise ValueError("Source version changed")
        for item in manifest["files"]:
            if hashlib.sha256((DATA_DIR/item["relative_path"]).read_bytes()).hexdigest()!=item["sha256"]:
                raise ValueError("Raw file changed: "+item["relative_path"])
        print(f"[원본 검증] {DATASET}: {manifest['document_count']} XML",flush=True)
        return manifest
    listing=json.loads(fetch(API+f"/contents/datasets/{REMOTE}?ref={SOURCE_VERSION}"))
    test=next(x for x in listing if x["name"]=="test")
    tree=json.loads(fetch(API+"/git/trees/"+test["sha"]))
    if tree.get("truncated"):raise ValueError("Truncated source tree")
    entries=[{"relative_path":"test/"+x["path"],"repository_path":f"datasets/{REMOTE}/test/"+x["path"],
              "git_blob_sha1":x["sha"]} for x in tree["tree"] if x["type"]=="blob" and x["path"].endswith(".xml")]
    references=json.loads(fetch(API+f"/contents/datasets/{REMOTE}/references?ref={SOURCE_VERSION}"))
    entries += [{"relative_path":"references/"+x["name"],"repository_path":x["path"],"git_blob_sha1":x["sha"]}
                for x in references if x["type"]=="file" and x["name"].startswith("test.")]
    # DUC-2001 uses unstemmed READER gold (only gold type upstream); preserve other upstream references without using them.
    if not any(x["relative_path"]=="references/test.reader.json" for x in entries):
        raise ValueError("Unstemmed reader gold not found")
    for rel,local in [(f"datasets/{REMOTE}/README.md","SOURCE_README.md"),("README.md","REPOSITORY_README.md"),("LICENSE","REPOSITORY_LICENSE")]:
        try:item=json.loads(fetch(API+"/contents/"+rel+"?ref="+SOURCE_VERSION))
        except Exception:
            if local=="SOURCE_README.md":continue
            raise
        entries.append({"relative_path":local,"repository_path":rel,"git_blob_sha1":item["sha"]})
    xmls=[x for x in entries if x["relative_path"].startswith("test/")]
    if len(xmls)!=EXPECTED_DOCUMENTS:raise ValueError(f"Expected {EXPECTED_DOCUMENTS}, found {len(xmls)}")
    def one(item):
        path=DATA_DIR/item["relative_path"];path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            payload=path.read_bytes()
        else:
            payload=fetch(RAW_ROOT+urllib.parse.quote(item["repository_path"],safe="/"))
        blob=hashlib.sha1(b"blob "+str(len(payload)).encode()+b"\0"+payload).hexdigest()
        if blob!=item["git_blob_sha1"]:raise ValueError("Git blob mismatch: "+str(path))
        if not path.exists():path.write_bytes(payload)
        return {**item,"sha256":hashlib.sha256(payload).hexdigest(),"size_bytes":len(payload)}
    completed=[]
    print(f"[다운로드] {DATASET}: {len(xmls)} XML + 정답·출처",flush=True)
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures=[executor.submit(one,x) for x in entries]
        for f in as_completed(futures):
            completed.append(f.result())
            if len(completed)%100==0:print(f"[다운로드] {DATASET}: {len(completed)}/{len(entries)}",flush=True)
    ids={Path(x["relative_path"]).stem for x in xmls}
    gold=json.loads((DATA_DIR/"references/test.reader.json").read_text(encoding="utf-8"))
    if set(gold)!=ids or any(not v for v in gold.values()):raise ValueError("Reference IDs/empty references")
    manifest={"source_repository":"https://github.com/boudinfl/ake-datasets","commit_sha":SOURCE_VERSION,
        "dataset":DATASET,"split":"test","document_count":len(xmls),"gold_file":"references/test.reader.json",
        "gold_annotation":"reader; unstemmed; all alternative strings per upstream entry flattened as in Inspec",
        "retrieved_utc":datetime.now(timezone.utc).isoformat(),"files":sorted(completed,key=lambda x:x["relative_path"])}
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest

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
    reconstructed, raw_positions, source_sentences = xml_source_map(BASE_DIR / f"{DATASET}_test" / "test" / f"{doc_id}.xml")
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


def write_excel(path, sheets):
    """Streaming research tables; Python XLSX authoring explicitly requested."""
    from openpyxl import Workbook, load_workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    wb=Workbook(write_only=True)
    for title, columns, records in sheets:
        ws=wb.create_sheet(title)
        ws.sheet_view.showGridLines=False
        ws.freeze_panes="B2"
        wide_terms=("abstract","keywords","text","surface","setting","value","json","reason","source","description")
        text_indices=[]
        for j,col in enumerate(columns,1):
            is_wide=any(t in str(col).lower() for t in wide_terms)
            width=100 if "abstract" in str(col).lower() else (72 if str(col).lower()=="value" else (48 if is_wide else (34 if "model" in str(col).lower() else 20)))
            ws.column_dimensions[get_column_letter(j)].width=width
            if is_wide:text_indices.append(j-1)
        header=[]
        for col in columns:
            c=WriteOnlyCell(ws,value=col);c.font=Font(name="Arial",size=10,bold=True,color="FFFFFF")
            c.fill=PatternFill("solid",fgColor="17365D");c.alignment=Alignment(horizontal="center",vertical="center",wrap_text=True)
            header.append(c)
        ws.row_dimensions[1].height=32
        ws.append(header)
        count=0
        for record in records:
            vals=[record.get(c) for c in columns] if isinstance(record,dict) else list(record)
            out=[]
            for j,v in enumerate(vals):
                if isinstance(v,(dict,list,tuple)): v=json.dumps(v,ensure_ascii=False)
                if isinstance(v,np.generic):v=v.item()
                if isinstance(v,float) and not math.isfinite(v): v=None
                if isinstance(v,str) and len(v)>32767:raise ValueError(f"Excel cell too long: {title}/{count}/{columns[j]}")
                c=WriteOnlyCell(ws,value=v)
                if isinstance(v,str):
                    c.data_type="s"
                    if j in text_indices:c.alignment=Alignment(vertical="top",wrap_text=True)
                elif isinstance(v,float):
                    c.number_format="0.000000"
                out.append(c)
            count+=1
            if len(columns)<=12 and any("abstract" in str(x).lower() for x in columns):
                longest=max((len(str(v)) for v,c in zip(vals,columns) if "abstract" in str(c).lower()),default=0)
                ws.row_dimensions[count+1].height=min(409,max(54,15*(1+math.ceil(longest/85))))
            elif title=="Run_Config":
                ws.row_dimensions[count+1].height=min(360,max(30,15*(1+math.ceil(len(str(vals[-1]))/62))))
            ws.append(out)
        ws.auto_filter.ref=f"A1:{get_column_letter(len(columns))}{count+1}"
    tmp=path.with_name(path.stem+".tmp.xlsx");wb.save(tmp);tmp.replace(path)
    # Re-open the actual export and verify all sheet names/headers.
    check=load_workbook(path,read_only=True,data_only=False)
    assert check.sheetnames==[s[0] for s in sheets]
    for title,columns,_ in sheets:
        assert list(next(check[title].values))==list(columns)
    check.close()

def config_rows(config):
    rows=[]
    for k,v in config.items():
        if isinstance(v,(dict,list)):
            text=json.dumps(v,ensure_ascii=False)
            v=text if len(text)<=1500 else f"{len(v)} entries; full values in JSON metadata; document IDs in Cohort_Selection"
        rows.append({"Setting":k,"Value":v})
    return rows


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only",action="store_true")
    args=parser.parse_args()
    manifest=download_source()
    gold=json.loads((DATA_DIR/"references/test.reader.json").read_text(encoding="utf-8"))
    ids=sorted(gold,key=lambda x:(int(x) if x.isdigit() else 0,x))
    rows=[]
    for doc_id in ids:
        raw,_,_=xml_source_map(DATA_DIR/"test"/f"{doc_id}.xml")
        rows.append({"Doc_ID":doc_id,"abstract":raw,
                     "keywords":", ".join(phrase for group in gold[doc_id] for phrase in group)})
    raw=pd.DataFrame(rows)
    raw.to_csv(RAW_CSV,index=False,encoding="utf-8-sig")
    if args.download_only:
        print(f"[원본 CSV] {RAW_CSV}",flush=True);return
    import stanza,torch
    torch.set_num_threads(1)
    pipeline=stanza.Pipeline("en",processors="tokenize,mwt,pos,lemma",tokenize_pretokenized=False,
        use_gpu=False,download_method=stanza.DownloadMethod.REUSE_RESOURCES,verbose=False)
    class PerDocumentCache:
        def __init__(self):self.parsed={}
        def __call__(self,text):
            if text not in self.parsed:self.parsed[text]=pipeline(text)
            return self.parsed[text]
    global nlp
    nlp=PerDocumentCache()
    cache_path=DATA_DIR/"preparation_checkpoint.jsonl"
    import inspect
    logic_sha=digest((inspect.getsource(preprocess_row)+inspect.getsource(annotate_document)+inspect.getsource(cleaned_with_offsets)).encode())
    cache_meta={"record_type":"checkpoint","dataset":DATASET,"source_commit":SOURCE_VERSION,
                "raw_sha256":digest(RAW_CSV.read_bytes()),"logic_sha256":logic_sha}
    docs=[]
    if cache_path.exists():
        cached=[json.loads(x) for x in cache_path.read_text(encoding="utf-8").splitlines() if x]
        if cached[0]!=cache_meta:raise ValueError("Preprocessing checkpoint has a different source/logic")
        docs=cached[1:]
        if [d["doc_id"] for d in docs]!=ids[:len(docs)]:raise ValueError("Checkpoint ID mismatch")
    else:cache_path.write_text(json.dumps(cache_meta)+"\n",encoding="utf-8")
    print(f"[전처리] {DATASET}: {len(docs)}/{len(rows)} 캐시, 261023 동일 함수",flush=True)
    with cache_path.open("a",encoding="utf-8") as stream:
        for number in range(len(docs),len(rows)):
            row=raw.iloc[number]
            nlp.parsed.clear()
            expected=preprocess_row(row.copy())
            doc=annotate_document(row,expected,nlp)
            docs.append(doc);stream.write(json.dumps(doc,ensure_ascii=False)+"\n");stream.flush()
            if (number+1)%25==0 or number+1==len(rows):
                print(f"[Stanza·위치] {DATASET}: {number+1}/{len(rows)}",flush=True)
    processed=pd.DataFrame([{"Doc_ID":d["doc_id"],"abstract":d["legacy_abstract"],"keywords":d["legacy_keywords"]} for d in docs])
    processed.to_csv(LEGACY_CSV,index=False,encoding="utf-8-sig")
    assert raw.Doc_ID.tolist()==processed.Doc_ID.tolist()==[d["doc_id"] for d in docs]
    selection=[]
    for d in docs:
        reason="included" if len(d["sentences"])>=2 and len(d["candidates"])>=15 else (
            "fewer_than_two_legacy_sentences" if len(d["sentences"])<2 else "fewer_than_15_unique_candidate_tokens")
        selection.append({"Doc_ID":d["doc_id"],"Legacy_Sentences":len(d["sentences"]),
            "Candidate_K":len(d["candidates"]),"Gold_K":len(d["gold_tokens"]),
            "Included":reason=="included","Reason":reason})
    selected=[d for d,r in zip(docs,selection) if r["Included"]]
    meta={"record_type":"metadata","schema_version":"261025-token-stanza-v2","dataset":DATASET,
          "documents":len(docs),"source_documents":len(docs),"source_commit":SOURCE_VERSION,
          "gold_file":"references/test.reader.json","evaluation_unit":"token",
          "raw_csv_sha256":digest(RAW_CSV.read_bytes()),"legacy_csv_sha256":digest(LEGACY_CSV.read_bytes()),
          "preprocessing":"Exact 261023 preprocess_row, independently checked against position-preserving annotation",
          "positions":"1-based original XML tokens; punctuation and excluded tokens retained in distance",
          "normalization":"one Porter pass; gold not lemmatized; absent tokens retained",
          "selection_rule":">=2 legacy sentence units and >=15 unique one-pass Porter candidates",
          "selection_min_candidates":15,"preprocessing_logic_sha256":logic_sha,
          "script_sha256":digest(Path(__file__).read_bytes()),
          "versions":{x:__import__("importlib.metadata",fromlist=["version"]).version(x)
                      for x in ["stanza","torch","pandas","nltk"]},
          "created_utc":datetime.now(timezone.utc).isoformat()}
    if FULL_FILE.exists():
        with FULL_FILE.open(encoding="utf-8") as previous_stream:
            previous_meta=json.loads(next(previous_stream))
        if {k:v for k,v in previous_meta.items() if k!="created_utc"}=={k:v for k,v in meta.items() if k!="created_utc"}:
            meta["created_utc"]=previous_meta["created_utc"]
    write_jsonl(FULL_FILE,meta,docs)
    cm={**meta,"documents":len(selected),"excluded_documents":len(docs)-len(selected),
        "source_prepared_sha256":digest(FULL_FILE.read_bytes()),"selected_doc_ids":[d["doc_id"] for d in selected]}
    write_jsonl(COHORT_FILE,cm,selected)
    pd.DataFrame(selection).to_csv(SELECTION_FILE,index=False,encoding="utf-8-sig")
    token_columns=["Doc_ID","annotation_index","position","original_end_position","source_positions","sentence_id",
                   "word","surface","lemma","pos","selected","graph_terms","char_begin","char_end"]
    def token_rows():
        for d in docs:
            for t in d["tokens"]:yield {"Doc_ID":d["doc_id"],**t}
    write_excel(XLSX_FILE,[
        ("Processed",list(processed.columns),processed.to_dict("records")),
        ("Raw_Documents",list(raw.columns),raw.to_dict("records")),
        ("Token_Positions",token_columns,token_rows()),
        ("Cohort_Selection",list(selection[0]),selection),
        ("Run_Config",["Setting","Value"],config_rows(cm))])
    print(f"[저장] {XLSX_FILE}",flush=True)
    print(f"[완료] {DATASET}: 원본 {len(docs)}, min15 {len(selected)}, 제외 {len(docs)-len(selected)}",flush=True)

if __name__=="__main__":
    if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf-8",errors="replace")
    main()
