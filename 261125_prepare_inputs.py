# -*- coding: utf-8 -*-
"""261125_prepare_inputs.py — 남아 있는 준비 파일에서 모델 입력과 정답 파일을 만든다 (2026-11-25).

VS Code에서 그대로 실행:  python 261125_prepare_inputs.py
- 이전 입력 폴더가 2026-11-25에 삭제되어 다시 만든다.
- 문서 선정: Inspec·WWW는 min15 선정 목록의 Included=True 문서, DUC-2001은 선정이 이미 반영된 준비 파일의 전체 문서.
- 정답 항목(gold_tokens, legacy_keywords)은 입력에서 빼고, 정답 토큰은 정답 파일에만 쓴다.
출력 폴더: 261125_입력/  ({자료}_input.jsonl, {자료}_labels.jsonl, manifest.json)
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"D:\대학원\논문\journal")
OUT = ROOT / '261125_입력'
SOURCES = {   # 자료: (준비 파일, 선정 목록, 사용할 문서 수)
    'Inspec': ('261025_Inspec_prepared.jsonl', '261025_Inspec_min15_selection.csv', 456),
    'WWW': ('261031_WWW_prepared.jsonl', '261031_WWW_min15_selection.csv', 1226),
    'DUC2001': ('261120_DUC2001_prepared_min15.jsonl', None, 303),
}
NOT_IN_INPUT = ('gold_tokens', 'legacy_keywords', 'record_type')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    manifest = {}
    for ds, (prepared, selection, expected) in SOURCES.items():
        with open(ROOT / prepared, encoding='utf-8') as f:
            records = [json.loads(line) for line in f if line.strip()]
        docs = {r['doc_id']: r for r in records if r['record_type'] == 'document'}
        if selection:
            table = pd.read_csv(ROOT / selection, encoding='utf-8-sig', dtype=str)
            ids = table[table.Included == 'True'].Doc_ID.tolist()
        else:
            ids = list(docs)
        assert len(ids) == len(set(ids)) == expected, (ds, len(ids))
        input_path, label_path = OUT / f'{ds}_input.jsonl', OUT / f'{ds}_labels.jsonl'
        with open(input_path, 'w', encoding='utf-8') as fi, open(label_path, 'w', encoding='utf-8') as fl:
            for doc_id in ids:
                d = docs[doc_id]
                fi.write(json.dumps({k: v for k, v in d.items() if k not in NOT_IN_INPUT}, ensure_ascii=False) + '\n')
                fl.write(json.dumps(dict(doc_id=doc_id, gold_tokens=d['gold_tokens']), ensure_ascii=False) + '\n')
        manifest[ds] = dict(documents=len(ids), prepared=prepared, prepared_sha256=sha256(ROOT / prepared),
                            selection=selection, input_sha256=sha256(input_path), labels_sha256=sha256(label_path))
        print(f'{ds}: {len(ids)}문서', flush=True)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
