# -*- coding: utf-8 -*-
"""261125_MultipartiteRank.py — MultipartiteRank (토큰 투영)

VS Code에서 그대로 실행:  python 261125_MultipartiteRank.py  [--dataset Inspec WWW DUC2001]
- 세 자료(Inspec, WWW, DUC-2001)에서 키워드를 추출하고 토큰 F1@5·10·15를 계산한다.
- 이 모델 안에서 위치 정보와 엔트로피의 기여를 함께 확인한다.
- 자체 포함 스크립트: 다른 모델 스크립트를 불러오지 않는다.
- 정답은 예측을 저장한 뒤 F1 매칭에만 읽는다.

변형(variant) 정의
  MultipartiteRank(토큰 투영): 후보 구 그래프(토픽 간 간선, 위치 간격 역수 가중, 첫 변형 강화) 점수를 토큰으로 투영.
  native       : 원래 구현
  position_off : 위치 정보를 끔. 토픽 간 간선 가중을 1로, 첫 변형 강화를 제거. 위치 기여 = native − position_off
  theta_deg   : 구조 가중 theta = 차수 (엔트로피 없음). 위치는 모델 원래 상태 유지
  theta_deg_E : 구조 가중 theta = 차수 x 엔트로피 E (DERank와 같은 정의). 위치는 모델 원래 상태 유지
                엔트로피 기여 = theta_deg_E − theta_deg  (차수 효과와 분리)
  * 엔트로피 E: 모델 그래프(방향 그래프는 (W+W^T)/2)의 Walktrap(steps=3) 커뮤니티에서 내부·외부 엔트로피 합

기여 정의 (문서 단위 짝지은 부트스트랩 95% 구간 포함)
  위치 기여   = F1(위치 있음) − F1(위치 없음)
  엔트로피 기여 = F1(엔트로피 있음) − F1(엔트로피 없음)
출력 폴더: 261125_모델별_결과/MultipartiteRank/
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


# ---------------------------------------------------------------------------- 모델 고유부

MODEL_TAG = 'MultipartiteRank'
SUBMODELS = ['MultipartiteRank_TokenProjection']
PAIRS = {'MultipartiteRank_TokenProjection': dict(pos=('native', 'position_off'), ent=('theta_deg_E', 'theta_deg'))}
EXTRA_CONTRASTS = {}
VARIANTS_TEXT = """  MultipartiteRank(토큰 투영): 후보 구 그래프(토픽 간 간선, 위치 간격 역수 가중, 첫 변형 강화) 점수를 토큰으로 투영.
  native       : 원래 구현
  position_off : 위치 정보를 끔. 토픽 간 간선 가중을 1로, 첫 변형 강화를 제거. 위치 기여 = native − position_off
  theta_deg   : 구조 가중 theta = 차수 (엔트로피 없음). 위치는 모델 원래 상태 유지
  theta_deg_E : 구조 가중 theta = 차수 x 엔트로피 E (DERank와 같은 정의). 위치는 모델 원래 상태 유지
                엔트로피 기여 = theta_deg_E − theta_deg  (차수 효과와 분리)
  * 엔트로피 E: 모델 그래프(방향 그래프는 (W+W^T)/2)의 Walktrap(steps=3) 커뮤니티에서 내부·외부 엔트로피 합"""


def mp_build(doc, use_position=True):
    """MultipartiteRank(토큰 투영) 후보 그래프. use_position=False이면 위치 간격 가중과 첫 변형 강화를 끈다."""
    candidates = sorted(doc["phrase_candidates"], key=lambda c: c["key"])
    nodes = [c["key"] for c in candidates]
    n = len(nodes)
    W = np.zeros((n, n))
    topic_ids = np.zeros(n, dtype=int)
    if n > 1:
        terms = sorted({term for c in candidates for term in c["key"].split()})
        term_id = {term: j for j, term in enumerate(terms)}
        binary = np.zeros((n, len(terms)), dtype=bool)
        for i, c in enumerate(candidates):
            for term in c["key"].split():
                binary[i, term_id[term]] = True
        distances = pdist(binary, metric="jaccard")
        topic_ids = fcluster(linkage(distances, method="average"), t=0.74, criterion="distance") - 1
    for i in range(n):
        for j in range(i + 1, n):
            if topic_ids[i] == topic_ids[j]:
                continue
            if not use_position:
                W[i, j] = W[j, i] = 1.0
                continue
            weight = 0.0
            for left in candidates[i]["occurrences"]:
                for right in candidates[j]["occurrences"]:
                    if left["start"] < right["start"]:
                        gap = right["start"] - left["end"]
                    else:
                        gap = left["start"] - right["end"]
                    gap = max(1, gap)      # 분리된 토큰이 같은 원문 토큰에 겹치는 경우의 사전 보정(평가 전 확정, 최소 간격 1)
                    weight += 1 / gap
            W[i, j] = W[j, i] = weight
    if use_position:
        base = W.copy()
        for topic in sorted(set(topic_ids.tolist())):
            members = [i for i in range(n) if topic_ids[i] == topic]
            if len(members) < 2:
                continue
            first = min(members, key=lambda i: (candidates[i]["first_position"], nodes[i]))
            boost = 1.1 * math.exp(1 / candidates[first]["first_position"])
            for outside in range(n):
                if topic_ids[outside] != topic:
                    W[outside, first] += boost * sum(base[other, outside] for other in members if other != first)
    return candidates, nodes, W


def mp_rank(doc, candidates, scores):
    words, _, _ = legacy_graph(doc)
    node_score = {word: 0.0 for word in words}
    for i, candidate in enumerate(candidates):
        members = set(candidate["node_tokens"])
        for word in members:
            node_score[word] += float(scores[i]) / len(members)
    total = sum(node_score.values())
    if total <= 0:
        node_score = {word: 1 / len(words) for word in words}
    else:
        node_score = {word: value / total for word, value in node_score.items()}
    positions = doc["legacy_positions"]
    return top15(doc, None, node_score, positions)


def run_variants(doc, submodel, ctx=None):
    candidates, nodes, W = mp_build(doc, True)
    _, _, W0 = mp_build(doc, False)
    out = {}
    out['native'] = mp_rank(doc, candidates, random_walk(W, max_iterations=1000)[0])
    out['position_off'] = mp_rank(doc, candidates, random_walk(W0, max_iterations=1000)[0])
    degree, hi, he, comm, det = entropy_features(nodes, (W + W.T) / 2.0)
    out['theta_deg'] = mp_rank(doc, candidates, random_walk(W * degree[None, :], row_threshold=1e-9, max_iterations=1000)[0])
    out['theta_deg_E'] = mp_rank(doc, candidates, random_walk(W * (degree * (hi + he))[None, :], row_threshold=1e-9, max_iterations=1000)[0])
    return out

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
