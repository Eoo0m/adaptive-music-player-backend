import json
import logging
import numpy as np
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from pydantic import BaseModel
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import silhouette_score

from database import get_db_pool
from config import T, TV_SIMGCL
from routes.auth import get_current_user
from routes.interest_profile import recompute_clusters

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/favorites")


class FavoriteRequest(BaseModel):
    track_key: str


@router.get("")
async def get_favorites(user: dict = Depends(get_current_user)):
    """내 관심 리스트 조회"""
    pool = await get_db_pool()
    rows = await pool.fetch(
        f"""
        SELECT
            f.track_key,
            f.created_at,
            t.title::text,
            t.artist::text,
            t.album::text,
            t.cover_image_url::text,
            t.apple_music_id::text,
            t.playlist_count
        FROM user_favorites f
        JOIN {T} t ON f.track_key = t.track_key
        WHERE f.user_id = $1::uuid
        ORDER BY f.created_at DESC
        """,
        user["user_id"]
    )

    return {
        "favorites": [
            {
                "track_key": row["track_key"],
                "title": row["title"],
                "artist": row["artist"],
                "album": row["album"],
                "cover_image_url": row["cover_image_url"],
                "apple_music_id": row["apple_music_id"],
                "playlist_count": row["playlist_count"],
                "added_at": row["created_at"].isoformat(),
            }
            for row in rows
        ]
    }


@router.post("")
async def add_favorite(
    request: FavoriteRequest,
    background_tasks: BackgroundTasks,
    user: dict = Depends(get_current_user),
):
    """곡 찜하기"""
    pool = await get_db_pool()
    try:
        await pool.execute(
            """
            INSERT INTO user_favorites (user_id, track_key)
            VALUES ($1::uuid, $2)
            ON CONFLICT (user_id, track_key) DO NOTHING
            """,
            user["user_id"], request.track_key
        )
        logger.info(f"Favorite added: user={user['user_id']}, track={request.track_key}")
        # 클러스터 재계산 (백그라운드)
        background_tasks.add_task(recompute_clusters, user["user_id"])
        return {"success": True}
    except Exception as e:
        logger.error(f"Add favorite error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to add favorite")


CLUSTER_MIN_SIZE = 4   # 이보다 작은 그룹의 곡은 가장 가까운 그룹으로 개별 재배정
CLUSTER_MAX_K = 10     # 최대 그룹 수


def _cluster_favorites(embs: np.ndarray) -> list[list[int]]:
    """
    찜 곡 그룹핑.
    1) L2 정규화 (코사인 기하) — SimGCL 임베딩은 norm이 1~8로 제각각이라 그대로 쓰면 왜곡됨
    2) Ward linkage 후 k ∈ [2, CLUSTER_MAX_K]를 silhouette(cosine)로 선택
       — 고정 거리 임계값은 임베딩 스케일/곡 수에 따라 결과가 크게 달라져서 사용하지 않음
    3) CLUSTER_MIN_SIZE 미만 그룹의 곡은 곡 단위로 가장 가까운 큰 그룹 centroid에 재배정
       — 작은 그룹을 통째로 합치면 한 그룹에 잔여 곡이 몰림
    """
    n = len(embs)
    X = embs / np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8)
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
        C = np.stack([X[labels == b].mean(axis=0) for b in big])
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-8)
        for i in np.where(np.isin(labels, small))[0]:
            labels[i] = big[int(np.argmax(C @ X[i]))]

    return [list(np.where(labels == l)[0]) for l in np.unique(labels)]


@router.get("/clustered")
async def get_favorites_clustered(user: dict = Depends(get_current_user)):
    """찜 목록을 Ward 클러스터링으로 그룹핑해서 반환"""
    pool = await get_db_pool()
    rows = await pool.fetch(
        f"""
        SELECT
            f.track_key, f.created_at,
            t.title::text, t.artist::text, t.album::text,
            t.cover_image_url::text, t.apple_music_id::text, t.playlist_count,
            te.embedding
        FROM user_favorites f
        JOIN {T} t ON f.track_key = t.track_key
        LEFT JOIN {TV_SIMGCL} te ON te.track_key = f.track_key
        WHERE f.user_id = $1::uuid
        ORDER BY f.created_at DESC
        """,
        user["user_id"]
    )

    if not rows:
        return {"clusters": []}

    # 임베딩 없는 곡 분리
    valid_rows = [r for r in rows if r["embedding"] is not None]
    no_emb_rows = [r for r in rows if r["embedding"] is None]

    def row_to_track(r):
        return {
            "track_key": r["track_key"],
            "title": r["title"],
            "artist": r["artist"],
            "album": r["album"],
            "cover_image_url": r["cover_image_url"],
            "apple_music_id": r["apple_music_id"],
            "playlist_count": r["playlist_count"],
            "added_at": r["created_at"].isoformat(),
        }

    if len(valid_rows) < 3:
        # 곡이 너무 적으면 클러스터 1개로 반환
        return {"clusters": [{"cluster_id": 1, "tracks": [row_to_track(r) for r in rows]}]}

    embs = np.array([
        json.loads(r["embedding"]) if isinstance(r["embedding"], str) else list(r["embedding"])
        for r in valid_rows
    ], dtype=np.float32)

    groups = _cluster_favorites(embs)

    # 결과 조립 (큰 그룹부터 cluster_id 부여)
    final_clusters = {}
    for new_id, idxs in enumerate(sorted(groups, key=len, reverse=True), start=1):
        final_clusters[new_id] = [row_to_track(valid_rows[i]) for i in idxs]

    # 임베딩 없는 곡은 마지막 클러스터에 추가
    if no_emb_rows:
        last_id = max(final_clusters.keys()) + 1
        final_clusters[last_id] = [row_to_track(r) for r in no_emb_rows]

    result = [
        {"cluster_id": cid, "tracks": tracks}
        for cid, tracks in sorted(final_clusters.items())
    ]
    return {"clusters": result}


@router.delete("/{track_key}")
async def remove_favorite(track_key: str, user: dict = Depends(get_current_user)):
    """찜 해제"""
    pool = await get_db_pool()
    result = await pool.execute(
        """
        DELETE FROM user_favorites
        WHERE user_id = $1::uuid AND track_key = $2
        """,
        user["user_id"], track_key
    )

    if result == "DELETE 0":
        raise HTTPException(status_code=404, detail="Favorite not found")

    logger.info(f"Favorite removed: user={user['user_id']}, track={track_key}")
    return {"success": True}
