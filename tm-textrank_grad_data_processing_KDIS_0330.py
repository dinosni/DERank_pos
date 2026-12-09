import os
import random
import pandas as pd
import gc
import stanza
import re
import torch
import numpy as np
from numpy.core.multiarray import _reconstruct

# 안전한 글로벌 등록
torch.serialization.add_safe_globals([_reconstruct, np.ndarray])

# torch.load를 패치하여 weights_only=False로 강제
original_torch_load = torch.load
def patched_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return original_torch_load(*args, **kwargs)
torch.load = patched_torch_load

# Stanza 다운로드 및 파이프라인 설정
stanza.download('en')
nlp = stanza.Pipeline('en', processors='tokenize,mwt,pos,lemma', tokenize_pretokenized=False, use_gpu=False)

# 입력 및 출력 디렉토리 설정
#input_dir = 'D:\\대학원\\논문\\textrank\\rawdata\\한국데이터정보과학회24년도\\'
#input_dir = 'D:\\대학원\\논문\\textrank\\rawdata\\인문사회과학연구\\'
#input_dir = 'D:\\대학원\\논문\\textrank\\rawdata\\한국심리학회\\'
input_dir = 'D:\\대학원\\논문\\textrank\\rawdata\\학위논문영문초록\\'

#output_dir = 'D:\\대학원\\논문\\textrank\\rawdata\\한국데이터정보과학회24년도_결과_0330\\'
#output_dir = 'D:\\대학원\\논문\\textrank\\rawdata\\인문사회과학연구_결과_0330\\'
#output_dir = 'D:\\대학원\\논문\\textrank\\rawdata\\한국심리학회_결과_0501\\'
output_dir = 'D:\\대학원\\논문\\textrank\\rawdata\\학위논문영문초록_결과\\'

# 전치사와 관사 리스트 (소문자로 변환하여 저장)
stop_words = {"in", "on", "at", "by", "with", "about", "against", "between", "into", "through", "during", "before", 
              "after", "above", "below", "to", "from", "up", "down", "in", "out", "off", "over", "under", "again", 
              "further", "then", "once", "a", "an", "the", "and", "of", "for", "nor", "but", "or", "so", "yet", "if",
              "while", "where", "when", "how", "why","that", "which", "who"}

# 출력 디렉토리 생성 (존재하지 않을 경우)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 전처리 함수 정의
import re

def preprocess_row(row):
    for column in ['abstract', 'title', 'keywords']:
        text = str(row[column])

        # 1) 컬럼별 허용 문자 설정
        if column == 'abstract':
            # 쉼표(,)와 문장기호(.!?) 보존
            allowed_pattern = r'[^A-Za-z0-9\s\.,!\?]'
        elif column == 'keywords':
            # 쉼표 보존, 그 외 특수문자 제거
            allowed_pattern = r'[^A-Za-z0-9\s,]'
        else:  # title
            # 쉼표 및 문장부호 제거
            allowed_pattern = r'[^A-Za-z0-9\s]'

        # 2) 특수문자 제거
        text_cleaned = re.sub(allowed_pattern, '', text)
        text_cleaned = re.sub(r'[\[\]{}()]', '', text_cleaned)
        text_cleaned = re.sub(r'\s+', ' ', text_cleaned).strip()

        # 3) 소문자 변환 및 숫자 제거
        text_cleaned = text_cleaned.lower()
        text_cleaned = re.sub(r'\d+', '', text_cleaned)

        # 4) Stanza 처리
        if column == 'abstract':
            segments = text_cleaned.split(',')
            processed_segments = []

            for seg in segments:
                seg = seg.strip()
                if not seg:
                    continue

                doc = nlp(seg)
                tokens = []
                for sent in doc.sentences:
                    for w in sent.words:
                        # (A) 명사·형용사, 일반동사는 기존 로직대로 lemma 수집
                        if w.upos in ['NOUN', 'ADJ']:
                            lemma = w.lemma.lower()
                            if (len(lemma) > 3
                                and lemma not in stop_words 
                                and not any(c.isdigit() for c in lemma)):
                                tokens.append(lemma)
                        # (B) 구두점(.!? )도 토큰으로 수집 → 중간 마침표 보존
                        elif w.upos == 'PUNCT' and w.text in '.!?':
                            tokens.append(w.text)

                if tokens:
                    # 토큰 결합 후, 구두점 앞 불필요 공백 제거
                    s = " ".join(tokens)
                    s = re.sub(r'\s+([\.!?])', r'\1', s)
                    processed_segments.append(s)

            # 쉼표로 재결합하여 구조 유지
            row[column] = ", ".join(processed_segments)

        else:
            # keywords, title은 stanza 처리 없이 정제된 텍스트 그대로
            row[column] = text_cleaned

    return row


# 전체 파일 목록을 가져오기
all_files = os.listdir(input_dir)
all_files = [f for f in all_files if f.endswith('.csv')]  # CSV 파일만 선택
processed_files = set(os.listdir(output_dir))  # 이미 전처리된 파일 목록을 set으로 저장

# 처리할 파일의 수를 설정하고 랜덤하게 샘플링
sample_size = 200000 # 샘플링할 파일 개수
files_to_process = [f for f in all_files if f not in processed_files]
random_files = random.sample(files_to_process, min(sample_size, len(files_to_process)))  # 파일 목록에서 랜덤 선택

# 샘플링된 파일을 처리
for filename in random_files:
    # 파일 경로 설정
    input_file_path = os.path.join(input_dir, filename)
    output_file_path = os.path.join(output_dir, filename)
    
    print(f"Processing file: {filename}")
    
    # CSV 파일 불러오기
    df = pd.read_csv(input_file_path, encoding='cp949', engine='python')
    
    # 전처리 수행
    df = df.apply(preprocess_row, axis=1)
    
    # 전처리된 데이터를 새로운 CSV 파일로 저장
    df.to_csv(output_file_path, index=False, encoding='utf-8-sig')
    print(f"Processed file saved to: {output_file_path}")
    
    # 메모리 정리
    gc.collect()

print("Random sample of files have been processed and saved successfully.")

