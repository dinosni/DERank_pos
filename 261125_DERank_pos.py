# -*- coding: utf-8 -*-
"""261125_DERank_pos.py — DERank_pos (동결 모델 R4A: 위치 정보를 결합한 DERank)

VS Code에서 그대로 실행:  python 261125_DERank_pos.py  [--dataset Inspec WWW DUC2001]
- 세 자료(Inspec, WWW, DUC-2001)에서 키워드를 추출하고 토큰 F1@5·10·15를 계산한다.
- 이 모델 안에서 위치 정보와 엔트로피의 기여를 함께 확인한다.
- 자체 포함 스크립트: 다른 모델 스크립트를 불러오지 않는다.
- 정답은 예측을 저장한 뒤 F1 매칭에만 읽는다.

변형(variant) 정의
  DERank_pos(R4A, 동결): 위치 우선도 pi(sum 1/p)를 재시작·목적지 가중(pi^0.5)·위치 가중 엔트로피·원문 거리 감쇠 kappa 네 경로로 DERank에 결합.
  native           : 동결 모델 R4A
  position_off     : 위치 정보를 모두 끔(pi=1, kappa=1, 균등 재시작) = 원래 DERank.  위치 기여 = native − position_off
  entropy_off      : 엔트로피를 끔(E=1). 위치 요소와 kappa 유지.                     엔트로피 기여 = native − entropy_off
  kappa_off        : 원문 거리 감쇠 kappa만 제거 (사후 탐색 분석).                    kappa 기여 = native − kappa_off
  control_freq     : 위치 순서 없이 출현 횟수만 위치 우선도로 사용, kappa 제거.        native − control_freq
  control_shuffle_seed0/1/2 : 원문 위치를 무작위 순열로 치환한 뒤 pi, kappa, 엔트로피를 다시 계산. 세 seed의 평균은 control_shuffle_mean

기여 정의 (문서 단위 짝지은 부트스트랩 95% 구간 포함)
  위치 기여   = F1(위치 있음) − F1(위치 없음)
  엔트로피 기여 = F1(엔트로피 있음) − F1(엔트로피 없음)
출력 폴더: 261125_모델별_결과/DERank_pos/
"""
import argparse
import hashlib
import json
import math
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import igraph as ig
import networkx as nx
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(r"D:\대학원\논문\journal")
DATA = {   # 자료별 입력·정답 폴더 (정답은 평가 단계에서만 읽는다)
    'Inspec': ROOT / '261125_입력',
    'WWW': ROOT / '261125_입력',
    'DUC2001': ROOT / '261125_입력',
}
XML_DIR = {'Inspec': ROOT / 'Inspec_test' / 'test',
           'WWW': ROOT / 'WWW_test' / 'test', 'DUC2001': ROOT / 'DUC2001_test' / 'test'}
RESULT_DIR = ROOT / '261125_모델별_결과'
ALPHA, TOLERANCE, MAX_ITERATIONS = 0.85, 1e-8, 100
K_VALUES = (5, 10, 15)
BOOTSTRAP = 20000
stemmer = PorterStemmer()


# ---------------------------------------------------------------------------- 공통 핵심 함수 (기존 비교모델 구현에서 그대로 가져옴)
def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def legacy_graph(doc):
    sents = [s["filtered"] for s in doc["sentences"]]
    vec = TfidfVectorizer(use_idf=True, norm="l2", token_pattern=r"(?u)\b\w+\b")
    X = vec.fit_transform(sents)
    nodes = list(vec.get_feature_names_out())
    cooc = (X.T @ X).tocoo()
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    mask = cooc.row < cooc.col
    for r, c, weight in zip(cooc.row[mask], cooc.col[mask], cooc.data[mask]):
        graph.add_edge(nodes[r], nodes[c], weight=float(weight))
    indexes = {node:i for i,node in enumerate(nodes)}
    W = np.zeros((len(nodes),len(nodes)))
    for u,v,data in graph.edges(data=True):
        W[indexes[u],indexes[v]] = W[indexes[v],indexes[u]] = data["weight"]
    return nodes,W,graph


def selected_positions(doc):
    positions = defaultdict(list)
    for token in doc["tokens"]:
        if token["selected"]:
            for term in token["graph_terms"]:
                positions[term].append(token["position"])
    return dict(positions)


def random_walk(matrix, preference=None, row_threshold=0.0, max_iterations=100,
                dangling_preference=None):
    n = len(matrix)
    if n == 0:
        return np.empty(0), np.zeros((0, 0)), {"PR_Converged": True, "PR_Iterations": 0,
                                              "PR_L1_Delta": 0.0, "PR_Zero_Rows": 0}
    p = np.full(n, 1 / n) if preference is None else np.asarray(preference, dtype=float)
    if p.shape != (n,) or not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ArithmeticError("개인화 벡터 오류")
    if preference is not None:
        p = p / p.sum()
    # An optional dangling vector controls zero-row completion explicitly.
    dangling = p if dangling_preference is None else np.asarray(dangling_preference, dtype=float)
    if dangling.shape != (n,) or not np.isfinite(dangling).all() or (dangling < 0).any() or dangling.sum() <= 0:
        raise ArithmeticError("dangling 확률 벡터 오류")
    if dangling_preference is not None and not np.isclose(dangling.sum(), 1.0, rtol=0, atol=1e-12):
        dangling = dangling / dangling.sum()
    if not np.isfinite(matrix).all() or (matrix < -1e-14).any():
        raise ArithmeticError("전이 가중치 오류")
    matrix = np.maximum(matrix, 0.0)
    totals = matrix.sum(axis=1)
    usable = totals > row_threshold
    P = np.zeros_like(matrix)
    P[usable] = matrix[usable] / totals[usable, None]
    P[~usable] = dangling
    if not np.allclose(P.sum(axis=1), 1.0, atol=1e-12):
        raise ArithmeticError("전이확률 행합 오류")
    scores = np.full(n, 1 / n)
    for iteration in range(1, max_iterations + 1):
        updated = ALPHA * (P.T @ scores) + (1 - ALPHA) * p
        delta = float(np.abs(updated - scores).sum())
        scores = updated
        if delta < TOLERANCE:
            break
    else:
        raise ArithmeticError(f"PageRank 미수렴: {delta}")
    if not np.isfinite(scores).all() or not np.isclose(scores.sum(), 1.0, atol=1e-12):
        raise ArithmeticError("PageRank 점수 오류")
    return scores, P, {"PR_Converged": True, "PR_Iterations": iteration,
                       "PR_L1_Delta": delta, "PR_Zero_Rows": int((~usable).sum()),
                       "PR_L1_Residual": float(np.abs(ALPHA * (P.T @ scores) + (1 - ALPHA) * p - scores).sum())}


def entropy_features(nodes, matrix, original_graph=None):
    n = len(nodes)
    indexes = {node:i for i,node in enumerate(nodes)}
    if original_graph is None:
        original_graph = nx.Graph()
        original_graph.add_nodes_from(nodes)
        for i in range(n):
            for j in range(i+1,n):
                if matrix[i,j]>0:
                    original_graph.add_edge(nodes[i],nodes[j],weight=float(matrix[i,j]))
    edges = [(indexes[u],indexes[v]) for u,v in original_graph.edges()]
    if not edges:
        communities=np.zeros(n,dtype=int)
        modularity,status=0.0,"no_edges_single_community"
    else:
        graph=ig.Graph(n=n,edges=edges,directed=False)
        clustering=graph.community_walktrap(steps=3).as_clustering()
        communities=np.asarray(clustering.membership,dtype=int)
        modularity,status=float(clustering.modularity),"walktrap_ok"
    degree_dict=dict(original_graph.degree(weight="weight"))
    degree=np.array([degree_dict[node] for node in nodes])
    h_int,h_ext=np.zeros(n),np.zeros(n)
    for i,node in enumerate(nodes):
        if degree[i]<=0:continue
        internal=[]
        weights=defaultdict(float)
        for neighbor,data in original_graph[node].items():
            j=indexes[neighbor];weight=float(data["weight"]);cid=int(communities[j])
            weights[cid]+=weight
            if communities[j]==communities[i]:internal.append(weight)
        if len(internal)>1:
            q=np.array(internal)/sum(internal)
            h_int[i]=-np.sum(q*np.log(q))
        pout=sum(value for cid,value in weights.items() if cid!=communities[i])/degree[i]
        if len(set(communities.tolist()))>1 and pout>0:
            r=np.array([value/degree[i]/pout for cid,value in weights.items() if cid!=communities[i] and value>0])
            h_ext[i]=-np.sum(r*np.log(r))
    return degree,h_int,h_ext,communities,{
        "Communities":len(set(communities.tolist())),"Modularity_Q":modularity,
        "Community_Status":status,"Community_SHA256":canonical_hash(communities.tolist())}


def rank_tokens(doc, node_score, positions, already_stemmed=False):
    ordered=sorted(node_score,key=lambda node:(-node_score[node],positions[node][0]))
    result=[];seen=set()
    for node in ordered:
        key=node if already_stemmed else stemmer.stem(node.lower())
        if key in seen:continue
        seen.add(key)
        result.append({"key":key,"surface":node,"score":float(node_score[node]),
                       "first_position":positions[node][0],"word_count":1,"node_tokens":[node],
                       "occurrences":positions[node]})
    if seen!={c["key"] for c in doc["candidates"]}:
        raise ValueError("모델 토큰 후보와 공통 고유 어간 후보가 다릅니다.")
    return result

def entropy_weighted(W, comm, wvec):
    """261120_DERank.entropy_features와 같은 규칙으로, 이웃 연결 가중치에 wvec(이웃의 가중)을 곱해 엔트로피를 계산."""
    n = len(comm)
    M = W * wvec[None, :]
    multi = len(set(comm.tolist())) > 1
    hi, he = np.zeros(n), np.zeros(n)
    for i in range(n):
        nb = np.nonzero(W[i] > 0)[0]
        if len(nb) == 0:
            continue
        same = nb[comm[nb] == comm[i]]
        if len(same) > 1:
            q = M[i, same] / M[i, same].sum()
            hi[i] = -np.sum(q * np.log(q))
        if multi:
            other = nb[comm[nb] != comm[i]]
            if len(other):
                tot = {}
                for j in other:
                    tot[int(comm[j])] = tot.get(int(comm[j]), 0.0) + M[i, j]
                r = np.array([v for v in tot.values() if v > 0]); r = r / r.sum()
                he[i] = -np.sum(r * np.log(r))
    return hi + he


def locality(occ, nodes, perm=None):
    """간선 국소성 kappa_ij = 1 / max(1, 두 토큰 원문 출현 위치 간 최소 거리). 매개변수 없음."""
    pos = []
    for node in nodes:
        q = np.array(sorted(occ[node]), dtype=int)
        if perm is not None:
            q = np.sort(perm[q - 1])
        pos.append(q)
    n = len(nodes); K = np.ones((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            dmin = np.min(np.abs(pos[i][:, None] - pos[j][None, :]))
            K[i, j] = K[j, i] = 1.0 / max(1, dmin)
    return K


def occurrences(d, nodes):
    occ = {n: set() for n in nodes}
    for t in d['tokens']:
        if t['selected']:
            for term in t['graph_terms']:
                if term in occ:
                    occ[term].update(t['source_positions'])
    assert all(occ.values()), '원문 위치가 없는 노드'
    return occ


def prior(occ, nodes, kind, perm=None):
    w = []
    for node in nodes:
        pos = np.array(sorted(occ[node]), dtype=float)
        if perm is not None:
            pos = np.array(sorted(perm[pos.astype(int) - 1]), dtype=float)
        if kind == 'sum':
            w.append(float(np.sum(1.0 / pos)))
        elif kind == 'first':
            w.append(float(1.0 / pos.min()))
        elif kind == 'freq':
            w.append(float(len(pos)))
        else:
            raise ValueError(kind)
    w = np.asarray(w)
    assert np.all(w > 0)
    return len(w) * w / w.sum()


def build(spec, degree, E, pi):
    """후보 스위치에서 (theta, restart 벡터)를 만든다. pi=None이면 위치 중립."""
    n = len(degree)
    one = np.ones(n)
    p = one if pi is None else pi
    theta = degree * E * (p ** spec['dest_exp'] if spec['dest'] else one)
    pref = (p / p.sum()) if (spec['restart'] and pi is not None) else None
    return theta, pref

# ---------------------------------------------------------------------------- 모델 고유부

MODEL_TAG = 'DERank_pos'
SUBMODELS = ['DERank_pos']
PAIRS = {'DERank_pos': dict(pos=('native', 'position_off'), ent=('native', 'entropy_off'))}
EXTRA_CONTRASTS = {'DERank_pos': [('Kappa', 'native', 'kappa_off'), ('vs_Freq', 'native', 'control_freq'),
                                  ('vs_Shuffle', 'native', 'control_shuffle_mean')]}
VARIANTS_TEXT = """  DERank_pos(R4A, 동결): 위치 우선도 pi(sum 1/p)를 재시작·목적지 가중(pi^0.5)·위치 가중 엔트로피·원문 거리 감쇠 kappa 네 경로로 DERank에 결합.
  native           : 동결 모델 R4A
  position_off     : 위치 정보를 모두 끔(pi=1, kappa=1, 균등 재시작) = 원래 DERank.  위치 기여 = native − position_off
  entropy_off      : 엔트로피를 끔(E=1). 위치 요소와 kappa 유지.                     엔트로피 기여 = native − entropy_off
  kappa_off        : 원문 거리 감쇠 kappa만 제거 (사후 탐색 분석).                    kappa 기여 = native − kappa_off
  control_freq     : 위치 순서 없이 출현 횟수만 위치 우선도로 사용, kappa 제거.        native − control_freq
  control_shuffle_seed0/1/2 : 원문 위치를 무작위 순열로 치환한 뒤 pi, kappa, 엔트로피를 다시 계산. 세 seed의 평균은 control_shuffle_mean"""
SHUFFLE_SEEDS = (0, 1, 2)
MAX_ITER = 200      # PageRank 최대 반복. 이론상 최악 약 118회 필요(감쇠 0.85, 허용오차 1e-8)
# 동결 모델 R4A 
SPEC = dict(kind='sum', dest=True, dest_exp=0.5, restart=True, entropy_pos=True, edge_local=True)


def check_frozen_spec():
    path = ROOT / '261125_DERank_pos_freeze.json'
    if path.exists():
        frozen = json.loads(path.read_text(encoding='utf-8'))['spec']
        for k, v in SPEC.items():
            assert frozen[k] == v, f'동결 모델과 다른 설정: {k}'


check_frozen_spec()


def xml_token_count(ds, doc_id):
    root = ET.fromstring((XML_DIR[ds] / f'{doc_id}.xml').read_bytes())
    n = len(root.findall('.//sentences/sentence/tokens/token'))
    assert n > 0
    return n


def walk(doc, nodes, W, theta, pref):
    score, P, det = random_walk(W * theta[None, :], preference=pref, row_threshold=1e-9, max_iterations=MAX_ITER)
    ranked = rank_tokens(doc, dict(zip(nodes, score)), doc["legacy_positions"])
    keys = [r['key'] for r in ranked][:15]
    assert len(keys) == len(set(keys)) == 15
    return keys


def run_variants(doc, submodel, ctx):
    nodes, W, graph = legacy_graph(doc)
    degree, hi, he, comm, cdet = entropy_features(nodes, W, graph)
    E = hi + he
    occ = occurrences(doc, nodes)
    N = xml_token_count(ctx['dataset'], doc['doc_id'])
    assert max(max(o) for o in occ.values()) <= N
    one = np.ones(len(nodes))
    pi = prior(occ, nodes, 'sum')
    kappa = locality(occ, nodes)
    ent = lambda p_: entropy_weighted(W, comm, p_)
    runs = {
        'native': (*build(SPEC, degree, ent(pi), pi), kappa),               # 동결 모델 R4A
        'position_off': (degree * E, None, None),                           # pi=1, kappa=1, 균등 재시작 -> 원래 DERank
        'entropy_off': (*build(SPEC, degree, one, pi), kappa),              # E=1 (위치 요소·kappa 유지)
        'kappa_off': (*build(SPEC, degree, ent(pi), pi), None),             # kappa만 제거 (사후 탐색 분석)
    }
    pf = prior(occ, nodes, 'freq')
    runs['control_freq'] = (*build(SPEC, degree, ent(pf), pf), None)        # 순서 없이 출현 횟수만
    for s in SHUFFLE_SEEDS:                                                 # 원문 위치를 무작위 순열로 치환
        perm = np.random.default_rng([s, ctx['index'], 7]).permutation(np.arange(1, N + 1))
        ps = prior(occ, nodes, 'sum', perm)
        runs[f'control_shuffle_seed{s}'] = (*build(SPEC, degree, ent(ps), ps), locality(occ, nodes, perm))
    return {name: walk(doc, nodes, W if kap is None else W * kap, theta, pref) for name, (theta, pref, kap) in runs.items()}

# ============================================================================ 공통 실행부 (모든 모델 스크립트 동일)
def rows(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def guard(x):
    """입력에 정답 필드가 없는지 검사한다."""
    if isinstance(x, dict):
        assert not any(k.lower() in ('gold_tokens', 'legacy_keywords', 'gold_labels', 'is_gold') for k in x)
        for v in x.values():
            guard(v)
    elif isinstance(x, list):
        for v in x:
            guard(v)


def load_inputs(ds):
    docs = list(rows(DATA[ds] / f'{ds}_input.jsonl'))
    for d in docs:
        guard(d)
    return docs


def load_labels(ds):
    return {x['doc_id']: set(x['gold_tokens']) for x in rows(DATA[ds] / f'{ds}_labels.jsonl')}


def top15(doc, nodes, scores, positions, already_stemmed=False):
    ranked = rank_tokens(doc, dict(zip(nodes, scores)) if not isinstance(scores, dict) else scores, positions,
                         already_stemmed=already_stemmed)
    keys = [r['key'] for r in ranked][:15]
    assert len(keys) == len(set(keys)) == 15
    return keys


def position_preference(nodes, positions):
    """위치 우선도 재시작 벡터 (PositionRank 정의): rho_i = sum 1/p, 합 1로 정규화. 위치는 1부터."""
    rho = np.array([sum(1.0 / p for p in positions[n]) for n in nodes])
    return rho / rho.sum()


def paired_ci(diff, rng):
    n = len(diff)
    means = np.empty(BOOTSTRAP)
    for s in range(0, BOOTSTRAP, 2000):
        k = min(2000, BOOTSTRAP - s)
        means[s:s + k] = diff[rng.integers(0, n, (k, n))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def evaluate(ds, submodel, predictions, labels):
    out = []
    for doc_id, variants in predictions:
        gold = labels[doc_id]
        for variant, keys in variants.items():
            for k in K_VALUES:
                tp = len(gold & set(keys[:k]))
                out.append(dict(Dataset=ds, Model=submodel, Variant=variant, Doc_ID=doc_id, K=k, Gold_K=len(gold),
                                TP=tp, F1=2 * tp / (k + len(gold))))
    return out


def summarize(doc_df):
    seeds = doc_df[doc_df.Variant.str.startswith('control_shuffle_seed')]
    if len(seeds):
        mean = seeds.groupby(['Dataset', 'Model', 'Doc_ID', 'K'], as_index=False).agg(Gold_K=('Gold_K', 'first'),
                                                                                    TP=('TP', 'mean'), F1=('F1', 'mean'))
        mean['Variant'] = 'control_shuffle_mean'
        doc_df = pd.concat([doc_df, mean[doc_df.columns]], ignore_index=True)
    summary = doc_df.groupby(['Dataset', 'Model', 'Variant', 'K'], sort=False).agg(F1=('F1', 'mean'), Documents=('Doc_ID', 'nunique')).reset_index()
    return doc_df, summary


def contributions(doc_df):
    rng = np.random.default_rng(20261120)
    rows_ = []
    for (ds, model), g in doc_df.groupby(['Dataset', 'Model'], sort=False):
        wide = g.pivot_table(index=['K', 'Doc_ID'], columns='Variant', values='F1')
        contrasts = [('Position', *PAIRS[model]['pos']), ('Entropy', *PAIRS[model]['ent'])] + \
                    [(n, a, b) for n, a, b in EXTRA_CONTRASTS.get(model, [])]
        for k in K_VALUES:
            w = wide.loc[k]
            for name, a, b in contrasts:
                diff = (w[a] - w[b]).to_numpy()
                lo, hi = paired_ci(diff, rng)
                rows_.append(dict(Dataset=ds, Model=model, K=k, Contrast=name, With=a, Without=b, F1_With=w[a].mean(),
                                  F1_Without=w[b].mean(), Contribution=diff.mean(), CI_Low=lo, CI_High=hi,
                                  Wins=int((diff > 0).sum()), Ties=int((diff == 0).sum()), Losses=int((diff < 0).sum()),
                                  Documents=len(diff), One_Hit_F1=2 / (k + g.Gold_K.mean()) / len(diff)))
    return pd.DataFrame(rows_)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', nargs='+', choices=list(DATA), default=list(DATA))
    ap.add_argument('--limit', type=int, default=None, help='시험용: 자료마다 앞 N문서만')
    ap.add_argument('--out', default=None, help='출력 폴더(기본: 261125_모델별_결과/모델명)')
    a = ap.parse_args()
    out = Path(a.out) if a.out else RESULT_DIR / MODEL_TAG
    out.mkdir(parents=True, exist_ok=True)
    all_docs = []
    for ds in a.dataset:
        docs = load_inputs(ds)
        if a.limit:
            docs = docs[:a.limit]
        labels = load_labels(ds)
        t0 = time.perf_counter()
        for submodel in SUBMODELS:
            preds = []
            for idx, doc in enumerate(docs):
                variants = run_variants(doc, submodel, dict(index=idx, dataset=ds))
                for keys in variants.values():
                    assert len(keys) == len(set(keys)) == 15
                preds.append((doc['doc_id'], variants))
            with open(out / f'predictions_{submodel}_{ds}.jsonl', 'w', encoding='utf-8') as f:   # 정답 매칭 전에 예측 저장
                for doc_id, variants in preds:
                    f.write(json.dumps(dict(doc_id=doc_id, model=submodel, predictions=variants), ensure_ascii=False) + '\n')
            all_docs += evaluate(ds, submodel, preds, labels)
        print(f'{ds}: {len(docs)}문서, {len(SUBMODELS)}개 모델, {time.perf_counter() - t0:.0f}초', flush=True)
    doc_df = pd.DataFrame(all_docs)
    doc_df, summary = summarize(doc_df)
    contrib = contributions(doc_df)
    doc_df.to_csv(out / 'documents_F1.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(out / 'summary_F1.csv', index=False, encoding='utf-8-sig')
    contrib.to_csv(out / 'contributions.csv', index=False, encoding='utf-8-sig')
    with pd.ExcelWriter(out / f'{MODEL_TAG}_결과.xlsx', engine='openpyxl') as xw:
        summary.pivot_table(index=['Dataset', 'Model', 'Variant'], columns='K', values='F1', sort=False).reset_index().to_excel(xw, sheet_name='Summary_F1', index=False)
        contrib.to_excel(xw, sheet_name='Contributions', index=False)
        pd.DataFrame([dict(Item='모델', Value=MODEL_TAG), dict(Item='변형 정의', Value=VARIANTS_TEXT.strip())]).to_excel(xw, sheet_name='Definitions', index=False)
    pd.set_option('display.width', 250)
    show = contrib[contrib.Contrast.isin(['Position', 'Entropy'])][['Dataset', 'Model', 'K', 'Contrast', 'F1_With', 'F1_Without', 'Contribution', 'CI_Low', 'CI_High']]
    print(show.round(4).to_string(index=False))


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    main()
