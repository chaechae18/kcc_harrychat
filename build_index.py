import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# 경로 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "refined_en_train_set.json")
VECTOR_DIR = os.path.join(BASE_DIR, "vector_store")
INDEX_PATH = os.path.join(VECTOR_DIR, "dialogue_index.faiss")
TEXT_PATH = os.path.join(VECTOR_DIR, "scene_texts.npy")

# 데이터 로드
with open(DATA_PATH, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 임베딩 모델
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

scene_texts = []

# ---------------------------
# 데이터 파싱 수정 부분
# ---------------------------
# data 자체가 {"Session-1": {...}} 형태이므로 바로 .items() 사용
for session_id, content in data.items():
    position = content.get("position", "Unknown Location")
    
    # scene이 리스트 형태이므로 하나로 합침
    scene_description = " ".join(content.get("scene", []))
    
    # dialogue가 리스트 형태 ["Petunia: ...", "Harry: ..."] 이므로 합침
    dialogue_text = "\n".join(content.get("dialogue", []))

    # 최종 임베딩될 텍스트 구성
    full_text = f"[{session_id}] Location: {position}\n"
    full_text += f"Context: {scene_description}\n"
    full_text += f"Dialogue:\n{dialogue_text}"
    
    scene_texts.append(full_text.strip())

print(f"총 {len(scene_texts)}개 세션 로드 완료.")

# 임베딩 생성 및 FAISS 저장 (기존과 동일)
scene_embeddings = embedding_model.encode(scene_texts, convert_to_numpy=True).astype("float32")
dimension = scene_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(scene_embeddings)

os.makedirs(VECTOR_DIR, exist_ok=True)
faiss.write_index(index, INDEX_PATH)
np.save(TEXT_PATH, np.array(scene_texts))

print("✅ FAISS index build 완료.")