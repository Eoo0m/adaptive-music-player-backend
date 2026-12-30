"""
찜 취향 클러스터링 — 모든 기능이 이 한 가지 방식을 공유한다.

쓰는 곳:
  - /favorites/clustered          → 사이트 취향 그룹 화면 (요청 시 계산)
  - interest_profile.recompute_clusters → user_interest_clusters 저장 (찜 추가/해제 시)
       → /recommend, /query-suggest, /smart-search 개인화가 저장된 medoid 사용
  - query_suggest._compute_medoids → medoid 없을 때 대체 경로

같은 찜 목록(같은 순서)을 넣으면 Ward는 결정적이라 화면 그룹 = 추천용 그룹이 보장된다.
"""

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import silhouette_score

CLUSTER_MIN_SIZE = 4      # 이보다 작은 그룹의 곡은 가장 가까운 그룹으로 개별 재배정
CLUSTER_MAX_K = 10        # 최대 그룹 수
MEDOIDS_PER_GROUP = 3     # 그룹당 대표곡 수


def _l2_normalize(embs: np.ndarray) -> np.ndarray:
    return embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8)


def cluster_favorites(embs: np.ndarray) -> list[list[int]]:
    """
    찜 곡 그룹핑 → 그룹별 인덱스 목록.
    1) L2 정규화 (코사인 기하) — SimGCL 임베딩은 norm이 1~8로 제각각이라 그대로 쓰면 왜곡됨
    2) Ward linkage 후 k ∈ [2, CLUSTER_MAX_K]를 silhouette(cosine)로 선택
       — 고정 거리 임계값은 임베딩 스케일/곡 수에 따라 결과가 크게 달라져서 사용하지 않음
    3) CLUSTER_MIN_SIZE 미만 그룹의 곡은 곡 단위로 가장 가까운 큰 그룹 centroid에 재배정
       — 작은 그룹을 통째로 합치면 한 그룹에 잔여 곡이 몰림
    """
    n = len(embs)
    X = _l2_normalize(embs)
    if n < 2 * CLUSTER_MIN_SIZE:
        return [list(range(n))]

    Z = linkage(X, method="ward", metric="euclidean")
    best = None
    for k in range(2, min(CLUSTER_MAX_K, n // CLUSTER_MIN_SIZE) + 1):
        labels = fcluster(Z, k, criterion="maxclust")
        if len(np.unique(labels)) < 2:
            continue
        score = silhouette_score(X, labels, metric="cosine")
        if best is None or score > best[0]:
            best = (score, labels)
    if best is None:
        return [list(range(n))]
    labels = best[1].copy()

    while True:
        ids, counts = np.unique(labels, return_counts=True)
        small, big = ids[counts < CLUSTER_MIN_SIZE], ids[counts >= CLUSTER_MIN_SIZE]
        if len(small) == 0 or len(big) == 0:
            break
        C = _l2_normalize(np.stack([X[labels == b].mean(axis=0) for b in big]))
        for i in np.where(np.isin(labels, small))[0]:
            labels[i] = big[int(np.argmax(C @ X[i]))]

    return [list(np.where(labels == l)[0]) for l in np.unique(labels)]


def pick_medoids(embs: np.ndarray, groups: list[list[int]], per_group: int = MEDOIDS_PER_GROUP) -> list[int]:
    """그룹마다 centroid(정규화 공간)에 코사인으로 가장 가까운 곡 최대 per_group개 → 인덱스 목록.
    큰 그룹부터 순서대로 반환."""
    X = _l2_normalize(embs)
    picked = []
    for idxs in sorted(groups, key=len, reverse=True):
        idxs = np.asarray(idxs)
        centroid = X[idxs].mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-8)
        order = np.argsort(-(X[idxs] @ centroid))[:per_group]
        picked.extend(int(idxs[j]) for j in order)
    return picked


def global_pooling(embs: np.ndarray) -> list:
    """전체 임베딩의 L2-정규화 평균 (Global Pooling 벡터): 정규화 → 평균 → 다시 정규화."""
    pooled = _l2_normalize(embs).mean(axis=0)
    norm = np.linalg.norm(pooled)
    return (pooled / norm if norm > 0 else pooled).tolist()
