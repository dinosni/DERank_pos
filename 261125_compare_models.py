# -*- coding: utf-8 -*-
"""261125_compare_models.py — 여섯 모델의 결과를 모아 비교표, 부트스트랩, 목표 판정을 만든다.

VS Code에서 그대로 실행:  python 261125_compare_models.py
입력 : 261125_모델별_결과/<모델>/documents_F1.csv  (각 모델 스크립트 261125_<모델>.py가 만든 문서별 F1)
출력 : 261125_모델별_결과/
        비교_F1.csv           자료별·K별 모델 F1 (모델 원래 상태 'native')
        목표판정.csv          DERank_pos의 세 차이(비교모델 우위, 위치 기여, 엔트로피 기여)와 충족 여부, 부트스트랩 구간
        기여_전체모델.csv      모든 모델의 위치 기여와 엔트로피 기여 (각 모델 스크립트의 contributions.csv를 합친 것)
        261125_모델비교_결과.xlsx

정의
  비교모델 6개 = TextRank(TF-IDF 그래프), TextRank(원래 공기 그래프), MGRank, DERank, PositionRank, MultipartiteRank(토큰 투영)
  베이스모델 우위 = DERank_pos F1 − 비교모델 6개 중 최대 F1
  위치 기여       = DERank_pos F1 − 위치 제거 F1 (위치 제거 = 원래 DERank)
  엔트로피 기여   = DERank_pos F1 − 엔트로피 제거 F1
  세 차이가 모두 양수이면 그 자료·K에서 목표 충족 (동률은 미충족).
  95% 구간은 문서 단위 짝지은 부트스트랩(20,000회). 판정에는 쓰지 않는다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\대학원\논문\journal")
RES = ROOT / '261125_모델별_결과'
TAGS = ['TextRank', 'MGRank', 'PositionRank', 'MultipartiteRank', 'DERank', 'DERank_pos']
BASELINES = ['TextRank_TFIDF', 'TextRank_OriginalGraph', 'MGRank', 'DERank', 'PositionRank', 'MultipartiteRank_TokenProjection']
DATASETS = ['Inspec', 'WWW', 'DUC2001']
ROLE = {'Inspec': '설계', 'WWW': '평가', 'DUC2001': '평가'}
K_VALUES = (5, 10, 15)
BOOTSTRAP = 20000


def paired_ci(diff, rng):
    n = len(diff)
    means = np.empty(BOOTSTRAP)
    for s in range(0, BOOTSTRAP, 2000):
        k = min(2000, BOOTSTRAP - s)
        means[s:s + k] = diff[rng.integers(0, n, (k, n))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    frames = [pd.read_csv(RES / t / 'documents_F1.csv', encoding='utf-8-sig', dtype={'Doc_ID': str}) for t in TAGS]
    doc = pd.concat(frames, ignore_index=True)
    doc['Key'] = doc['Model'] + '|' + doc['Variant']
    wide = doc.pivot_table(index=['Dataset', 'K', 'Doc_ID'], columns='Key', values='F1')
    # 모든 모델이 같은 문서 집합을 평가했는지 확인
    for ds in DATASETS:
        sub = wide.loc[ds]
        assert sub[[f'{b}|native' for b in BASELINES] + ['DERank_pos|native']].notna().all().all(), f'{ds}: 모델마다 평가 문서가 다르다'
    # 1) 비교표
    cmp_rows = []
    for ds in DATASETS:
        for k in K_VALUES:
            w = wide.loc[(ds, k)]
            row = dict(Dataset=ds, Role=ROLE[ds], K=k, Documents=len(w))
            for b in BASELINES:
                row[b] = w[f'{b}|native'].mean()
            row['DERank_pos'] = w['DERank_pos|native'].mean()
            cmp_rows.append(row)
    comparison = pd.DataFrame(cmp_rows)
    # 2) 목표 판정
    rng = np.random.default_rng(20261120)
    goal_rows = []
    gold_k = doc[doc.Model == 'DERank_pos'].groupby(['Dataset', 'K']).Gold_K.mean()
    for ds in DATASETS:
        for k in K_VALUES:
            w = wide.loc[(ds, k)]
            means = {b: w[f'{b}|native'].mean() for b in BASELINES}
            best = max(means, key=means.get)
            full = w['DERank_pos|native']
            parts = {'Baseline': full - w[f'{best}|native'], 'Position': full - w['DERank_pos|position_off'],
                     'Entropy': full - w['DERank_pos|entropy_off']}
            row = dict(Dataset=ds, Role=ROLE[ds], K=k, Documents=len(w), DERank_pos=full.mean(), Best_Baseline=best,
                       Baseline_F1=means[best], No_position_F1=w['DERank_pos|position_off'].mean(),
                       No_entropy_F1=w['DERank_pos|entropy_off'].mean())
            for name, d in parts.items():
                arr = d.to_numpy(); lo, hi = paired_ci(arr, rng)
                row[f'{name}_Gain'] = arr.mean(); row[f'{name}_CI_Low'] = lo; row[f'{name}_CI_High'] = hi
            row['One_Hit_F1'] = 2 / (k + gold_k[(ds, k)]) / len(w)
            row['All_Met'] = all(row[f'{n}_Gain'] > 0 for n in ('Baseline', 'Position', 'Entropy'))
            goal_rows.append(row)
    goals = pd.DataFrame(goal_rows)
    # 3) 모든 모델의 위치·엔트로피 기여
    contrib = pd.concat([pd.read_csv(RES / t / 'contributions.csv', encoding='utf-8-sig') for t in TAGS], ignore_index=True)
    comparison.to_csv(RES / '비교_F1.csv', index=False, encoding='utf-8-sig')
    goals.to_csv(RES / '목표판정.csv', index=False, encoding='utf-8-sig')
    contrib.to_csv(RES / '기여_전체모델.csv', index=False, encoding='utf-8-sig')
    with pd.ExcelWriter(RES / '261125_모델비교_결과.xlsx', engine='openpyxl') as xw:
        comparison.to_excel(xw, sheet_name='Comparison_F1', index=False)
        goals.to_excel(xw, sheet_name='Goals_DERank_pos', index=False)
        contrib.to_excel(xw, sheet_name='Contributions_All', index=False)
        pv = contrib[contrib.Contrast.isin(['Position', 'Entropy'])].pivot_table(index=['Dataset', 'Model', 'K'], columns='Contrast', values='Contribution', sort=False).reset_index()
        pv.to_excel(xw, sheet_name='Contribution_Summary', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    short = {'TextRank_TFIDF': 'TR_TFIDF', 'TextRank_OriginalGraph': 'TR_공기', 'MultipartiteRank_TokenProjection': 'MPRank'}
    print('=== 모델별 F1 (원래 상태)'); print(comparison.rename(columns=short).round(4).to_string(index=False))
    print('\n=== DERank_pos 목표 판정')
    print(goals[['Dataset', 'K', 'DERank_pos', 'Best_Baseline', 'Baseline_Gain', 'Position_Gain', 'Entropy_Gain', 'One_Hit_F1', 'All_Met']].round(4).to_string(index=False))
    t = goals[goals.Role != '설계']
    print(f"\n평가 자료 6개 조건 중 충족 {int(t.All_Met.sum())}개 (설계 자료 Inspec {int(goals[goals.Role == '설계'].All_Met.sum())}/3)")


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    main()
