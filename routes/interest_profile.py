"""
유저 취향 클러스터 계산 및 저장 (user_interest_clusters)

찜 추가/해제 시 백그라운드로 1회 계산 → /recommend, /query-suggest, /smart-search가 저장값 재사용.

알고리즘 (clustering.py — 사이트 /favorites/clustered와 같은 함수·같은 입력):
  1. 유저 찜 전체의 SimGCL 64d 임베딩 조회
  2. 찜 <= 5곡이면 저장값 삭제 (recommend는 ANN fallback)
  3. Global Pooling 벡터 (L2 정규화 평균)
  4. cluster_favorites: L2 정규화 → Ward → silhouette로 k 선택 → 4곡 미만 그룹 재배정
  5. 그룹마다 centroid에 가까운 대표곡 최대 3개 → upsert
"""

import json
import logging
import numpy as np
from fastapi import APIRouter, Depends

from clustering import cluster_favorites, pick_medoids, global_pooling
from database import get_db_pool
from config import T, TV_SIMGCL, TV_CLIP
from routes.auth import get_current_user

logger = logging.getLogger(__name__)

router = APIRouter()

MIN_TRACKS_FOR_CLUSTERING = 6   # 5개 이하면 클러스터 없음


def _compute_clusters(embeddings: np.ndarray, track_keys: list[str]):
    """
    cluster_favorites + 그룹별 대표곡 + Global Pooling.
    Returns: (k, medoid_vectors, medoid_track_keys, global_vector)
    — medoid_vectors는 원본(정규화 전) 64d: playlist_proj가 원본 스케일로 학습됨
    """
    groups = cluster_favorites(embeddings)
    medoid_idx = pick_medoids(embeddings, groups)
    return (
        len(groups),
        [embeddings[i].tolist() for i in medoid_idx],
        [track_keys[i] for i in medoid_idx],
        global_pooling(embeddings),
    )


async def recompute_clusters(user_id: str):
    """
    favorites POST/DELETE 후 백그라운드로 호출.
    clustering 수행 후 user_interest_clusters upsert.
    """
    try:
        pool = await get_db_pool()

        # 찜 전체 임베딩 조회 — /favorites/clustered와 같은 집합·같은 순서여야 그룹이 일치함
        rows = await pool.fetch(
            f"""
            SELECT f.track_key, te.embedding
            FROM user_favorites f
            JOIN {T} t ON f.track_key = t.track_key
            JOIN {TV_SIMGCL} te ON f.track_key = te.track_key
            WHERE f.user_id = $1::uuid
            ORDER BY f.created_at DESC, f.track_key
            """,
            user_id
        )

        if len(rows) < MIN_TRACKS_FOR_CLUSTERING:
            # 찜 해제로 기준 미만이 되면 예전 취향이 남지 않도록 삭제
            await pool.execute("DELETE FROM user_interest_clusters WHERE user_id = $1::uuid", user_id)
            await pool.execute("DELETE FROM user_query_suggestions WHERE user_id = $1", user_id)
            logger.info(f"[cluster] user={user_id} tracks={len(rows)} < {MIN_TRACKS_FOR_CLUSTERING}, cleared")
            return

        track_keys = []
        emb_list = []
        for row in rows:
            emb = row["embedding"]
            if isinstance(emb, str):
                emb = json.loads(emb)
            track_keys.append(row["track_key"])
            emb_list.append(emb)

        embeddings = np.array(emb_list, dtype=np.float32)

        k, medoid_vectors, medoid_keys, global_vec = _compute_clusters(embeddings, track_keys)

        # medoid track_key들의 projected_embedding(512d) 조회
        proj_rows = await pool.fetch(
            f"""
            SELECT track_key, projected_embedding
            FROM {TV_CLIP}
            WHERE track_key = ANY($1) AND projected_embedding IS NOT NULL
            """,
            medoid_keys,
        )
        proj_map = {}
        for r in proj_rows:
            emb = r["projected_embedding"]
            if isinstance(emb, str):
                emb = json.loads(emb)
            proj_map[r["track_key"]] = emb

        projected_medoids = [proj_map[k] for k in medoid_keys if k in proj_map]

        await pool.execute(
            """
            INSERT INTO user_interest_clusters (user_id, k, medoids, track_keys, global_embedding, projected_medoids, updated_at)
            VALUES ($1::uuid, $2, $3::jsonb, $4::jsonb, $5::jsonb, $6::jsonb, NOW())
            ON CONFLICT (user_id) DO UPDATE
              SET k = EXCLUDED.k,
                  medoids = EXCLUDED.medoids,
                  track_keys = EXCLUDED.track_keys,
                  global_embedding = EXCLUDED.global_embedding,
                  projected_medoids = EXCLUDED.projected_medoids,
                  updated_at = NOW()
            """,
            user_id,
            k,
            json.dumps(medoid_vectors),
            json.dumps(medoid_keys),
            json.dumps(global_vec),
            json.dumps(projected_medoids) if projected_medoids else None,
        )

        logger.info(f"[interest_profile] user={user_id} k={k} medoids={medoid_keys}")

        # query-suggest 캐시 갱신
        from routes.query_suggest import compute_and_cache_suggestions, _caption_embs
        if _caption_embs is not None:
            medoid_arr = np.array(medoid_vectors, dtype=np.float32)
            await compute_and_cache_suggestions(user_id, medoid_arr, pool)

    except Exception as e:
        logger.error(f"[interest_profile] recompute_clusters error user={user_id}: {e}")


@router.post("/interest-profile")
async def interest_profile(user: dict = Depends(get_current_user)):
    """
    수동으로 interest profile 재계산 트리거 (테스트/디버그용).
    favorites POST에서 자동 호출되므로 보통 직접 호출 불필요.
    """
    await recompute_clusters(user["user_id"])
    pool = await get_db_pool()
    row = await pool.fetchrow(
        "SELECT k, track_keys FROM user_interest_clusters WHERE user_id = $1::uuid",
        user["user_id"]
    )
    if not row:
        return {"k": 0, "medoid_track_keys": [], "skipped": True}
    return {"k": row["k"], "medoid_track_keys": json.loads(row["track_keys"]), "skipped": False}
