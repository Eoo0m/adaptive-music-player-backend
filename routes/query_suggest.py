"""
트랙 목록 → 쿼리 추천 (/query-suggest)

알고리즘:
  1. medoid: user_interest_clusters 저장값 (없으면 track_keys를 clustering.py로 클러스터링)
  2. medoid → playlist_proj → CLIP shared space (512d)
  3. 플리 캡션 임베딩들(caption_embs.npy)과 cosine 유사도 → medoid별 softmax 집계(τ=0.05)
  4. top-40 풀에서 20개 선택 → user_query_suggestions에 쿼리 텍스트만 저장 (찜 추가/해제 시)
  5. 반환 시 랜덤 3개 뽑아 query_mood_cache에서 트랙 조회
"""

import json
import logging
import re
import numpy as np
import torch

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from scipy.special import logsumexp

from clustering import cluster_favorites, pick_medoids
from config import TV_SIMGCL
from database import get_db_pool
from models import playlist_clip_model, device
from telemetry import elapsed_ms, get_request_id, now_ms

logger = logging.getLogger(__name__)

router = APIRouter()

MAX_QUERIES = 3
CACHE_SIZE = 20
SUGGEST_TAU = 0.05  # medoid 유사도 softmax 집계 온도: 0에 가까울수록 max, 클수록 mean

# 서버 시작 시 main.py에서 주입
_caption_embs: Optional[np.ndarray] = None   # (N, 512)
_caption_norm: Optional[np.ndarray] = None   # (N, 512) L2 정규화본 — 요청마다 재계산하지 않도록 미리 계산
_caption_texts: Optional[np.ndarray] = None  # (N,)


def set_caption_state(embs: np.ndarray, texts: np.ndarray):
    global _caption_embs, _caption_norm, _caption_texts
    _caption_embs = embs
    _caption_norm = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
    _caption_texts = texts


def normalize_caption(text: str) -> str:
    """키워드 비교용 정규화 — 대소문자·공백·하이픈 등 무시 ('hip-hop' == 'Hip Hop')"""
    return re.sub(r"[\s\-_.'’&/]+", "", str(text).lower())


def pick_unique(order_idx, k: int, exclude: tuple = ()) -> list:
    """순위대로 caption index를 보며 같은 키워드(정규화 기준)는 건너뛰고 k개 선택.
    exclude: 제외할 텍스트 (예: 검색어 자체)"""
    seen = {normalize_caption(t) for t in exclude}
    picked = []
    for i in order_idx:
        key = normalize_caption(_caption_texts[i])
        if key in seen:
            continue
        seen.add(key)
        picked.append(int(i))
        if len(picked) == k:
            break
    return picked


def project_medoids(medoid_embs: np.ndarray) -> np.ndarray:
    """SimGCL 64d medoid (k, 64) → playlist_proj → L2 정규화된 CLIP 512d (k, 512)"""
    with torch.no_grad():
        t = torch.tensor(medoid_embs, dtype=torch.float32).to(device)
        proj = playlist_clip_model.playlist_proj(t).cpu().numpy()
    return proj / (np.linalg.norm(proj, axis=1, keepdims=True) + 1e-8)


def aggregate_medoid_sims(S: np.ndarray, tau: float = SUGGEST_TAU) -> np.ndarray:
    """medoid별 caption 유사도 (k, N) → caption별 점수 (N,)

    평균은 여러 취향의 중간에 있는 무난한 caption을 올려서 취향이 뭉개짐 →
    softmax 집계(logsumexp)로 '어느 한 취향에라도 잘 맞는' caption을 올림.
    - log k 를 빼서 항상 mean ≤ 결과 ≤ max (k=1이면 그대로)
    """
    k = S.shape[0]
    return tau * (logsumexp(S / tau, axis=0) - np.log(k))


def medoid_caption_scores(medoid_embs: np.ndarray, tau: float = SUGGEST_TAU) -> np.ndarray:
    """SimGCL medoid들 → caption별 취향 점수 (N,)"""
    return aggregate_medoid_sims(project_medoids(medoid_embs) @ _caption_norm.T, tau)


class QuerySuggestRequest(BaseModel):
    track_keys: List[str]
    user_id: Optional[str] = None
    max_queries: Optional[int] = MAX_QUERIES


def _compute_medoids(embeddings: np.ndarray) -> np.ndarray:
    """user_interest_clusters가 없을 때 대체 경로 — 추천용 클러스터와 같은 방식(clustering.py)."""
    medoid_idx = pick_medoids(embeddings, cluster_favorites(embeddings))
    return embeddings[medoid_idx].astype(np.float32)


def _select_queries(medoid_embs: np.ndarray, size: int) -> list:
    """medoid 임베딩 → caption 취향 점수(softmax 집계) → top-40 풀에서 size개 랜덤 선택."""
    sims = medoid_caption_scores(medoid_embs)

    # 상위 40개 풀 (같은 키워드 표기 중복 'hip-hop'/'hip hop'은 하나만)
    top_pool_idx = pick_unique(np.argsort(-sims), 40)
    chosen_idx = np.random.choice(top_pool_idx, size=min(size, len(top_pool_idx)), replace=False)
    return [str(_caption_texts[i]) for i in chosen_idx]


async def compute_and_cache_suggestions(user_id: str, medoid_embs: np.ndarray, pool):
    """medoid 임베딩 → 쿼리 20개 선택 → user_query_suggestions에 텍스트만 저장"""
    try:
        queries = _select_queries(medoid_embs, CACHE_SIZE)
        await pool.execute(
            """
            INSERT INTO user_query_suggestions (user_id, suggestions, updated_at)
            VALUES ($1, $2::jsonb, NOW())
            ON CONFLICT (user_id) DO UPDATE
              SET suggestions = EXCLUDED.suggestions, updated_at = NOW()
            """,
            user_id, json.dumps(queries)
        )
        logger.info(f"[query_suggest] cached for user={user_id} queries={queries}")
    except Exception as e:
        logger.error(f"[query_suggest] compute_and_cache error user={user_id}: {e}")


@router.post("/query-suggest")
async def query_suggest(request: QuerySuggestRequest):
    """트랙 목록 → 추천 검색 쿼리 + 각 쿼리의 mood 검색 결과 반환"""
    t0 = now_ms()
    rid = get_request_id()

    if _caption_embs is None:
        raise HTTPException(status_code=503, detail="Caption embeddings not loaded yet")
    if not request.track_keys:
        raise HTTPException(status_code=400, detail="track_keys is empty")

    logger.info(f"[{rid}] /query-suggest tracks={len(request.track_keys)}")

    pool = await get_db_pool()
    max_q = request.max_queries or MAX_QUERIES

    # 1. user_query_suggestions 캐시에서 쿼리 텍스트 조회
    queries = None
    if request.user_id:
        cache_row = await pool.fetchrow(
            "SELECT suggestions FROM user_query_suggestions WHERE user_id = $1",
            request.user_id,
        )
        if cache_row:
            all_queries = json.loads(cache_row["suggestions"])
            chosen = np.random.choice(len(all_queries), size=min(max_q, len(all_queries)), replace=False)
            queries = [all_queries[i] for i in chosen]

    # 2. 캐시 없으면 직접 계산
    if queries is None:
        medoid_embs = None
        if request.user_id:
            cluster_row = await pool.fetchrow(
                "SELECT medoids::text FROM user_interest_clusters WHERE user_id = $1",
                request.user_id,
            )
            if cluster_row and cluster_row["medoids"]:
                medoid_embs = np.array(json.loads(cluster_row["medoids"]), dtype=np.float32)

        if medoid_embs is None:
            rows = await pool.fetch(
                f"SELECT track_key, embedding::text FROM {TV_SIMGCL} WHERE track_key = ANY($1)",
                request.track_keys,
            )
            if not rows:
                raise HTTPException(status_code=404, detail="No embeddings found for given track_keys")
            embs = [json.loads(r["embedding"]) if isinstance(r["embedding"], str) else r["embedding"] for r in rows]
            medoid_embs = _compute_medoids(np.array(embs, dtype=np.float32))

        queries = _select_queries(medoid_embs, max_q)

    # 3. query_mood_cache에서 트랙 조회
    cache_rows = await pool.fetch(
        "SELECT query, tracks FROM query_mood_cache WHERE query = ANY($1)",
        queries,
    )
    track_map = {r["query"]: json.loads(r["tracks"]) for r in cache_rows}

    result_items = [
        {"query": q, "tracks": track_map.get(q, [])}
        for q in queries
    ]

    logger.info(f"[{rid}] total={elapsed_ms(t0):.1f}ms queries={queries}")
    return {"suggestions": result_items, "k": len(result_items)}
