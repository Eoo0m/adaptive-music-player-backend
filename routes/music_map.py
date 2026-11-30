import json as json_module
import logging
import time

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import List, Optional

from database import get_db_pool
from config import T, TV_SIMGCL
from routes.auth import get_optional_user

logger = logging.getLogger(__name__)
router = APIRouter()


class MusicMapRequest(BaseModel):
    track_keys: List[str]
    favorite_keys: Optional[List[str]] = []
    fill_per_seed: Optional[int] = 10


@router.get("/top-tracks")
async def top_tracks(limit: int = 10):
    pool = await get_db_pool()
    rows = await pool.fetch(
        f"""
        SELECT t.track_key::text, t.title::text, t.artist::text, t.album::text,
               t.cover_image_url::text, t.playlist_count
        FROM {T} t
        ORDER BY t.playlist_count DESC
        LIMIT $1
        """,
        limit,
    )
    return {"tracks": [dict(r) for r in rows]}


@router.post("/music-map")
async def music_map(request: MusicMapRequest, user: dict | None = Depends(get_optional_user)):
    """
    취향 지도: 임베딩 MDS → cols×rows 격자에 Hungarian 최적 배치
    1. 찜곡 + fill 곡 임베딩 수집
    2. 전체 임베딩 MDS → 2D 좌표
    3. cols×rows 격자 셀 생성
    4. Hungarian으로 트랙↔셀 1:1 최적 매칭
    """
    if len(request.track_keys) < 1:
        raise HTTPException(status_code=400, detail="트랙을 1개 이상 입력해주세요")
    if len(request.track_keys) > 100:
        raise HTTPException(status_code=400, detail="트랙은 최대 100개까지 입력 가능합니다")

    t0 = time.perf_counter()
    def elapsed(label: str):
        logger.info(f"  [{label}] {(time.perf_counter() - t0)*1000:.0f}ms")

    pool = await get_db_pool()

    # ── 1. 찜곡 조회 ──────────────────────────────────────────────────────────
    seed_rows = await pool.fetch(
        f"""
        SELECT t.track_key::text, t.title::text, t.artist::text, t.album::text,
               t.cover_image_url::text, t.playlist_count, t.apple_music_id::text,
               te.embedding::text
        FROM {TV_SIMGCL} te
        JOIN {T} t ON t.track_key = te.track_key
        WHERE te.track_key = ANY($1::text[])
        """,
        request.track_keys,
    )
    if not seed_rows:
        raise HTTPException(status_code=404, detail="트랙을 찾을 수 없습니다")

    elapsed("1. 찜곡 조회")

    fav_keys_found = [r["track_key"] for r in seed_rows]
    fav_set = set(fav_keys_found)
    favorite_set = set(request.favorite_keys or [])

    all_embs: dict[str, np.ndarray] = {}
    row_map: dict[str, dict] = {}
    for r in seed_rows:
        emb = r["embedding"]
        if isinstance(emb, str):
            emb = json_module.loads(emb)
        all_embs[r["track_key"]] = np.array(emb, dtype=np.float32)
        row_map[r["track_key"]] = r

    # ── 2. fill ANN 조회 ──────────────────────────────────────────────────────
    fill_per_seed = max(request.fill_per_seed, 5)
    ann_emb_strs = [str(all_embs[k].tolist()) for k in fav_keys_found]

    fill_rows = await pool.fetch(
        f"""
        WITH seeds(seed_key, seed_emb) AS (
            SELECT s.seed_key, s.seed_emb::vector
            FROM unnest($1::text[], $2::text[]) AS s(seed_key, seed_emb)
        )
        SELECT DISTINCT ON (t.track_key)
               seeds.seed_key::text,
               t.track_key::text, t.title::text, t.artist::text, t.album::text,
               t.cover_image_url::text, t.playlist_count, t.apple_music_id::text,
               t.embedding
        FROM seeds
        CROSS JOIN LATERAL (
            SELECT te.track_key, tr.title, tr.artist, tr.album,
                   tr.cover_image_url, tr.playlist_count, tr.apple_music_id,
                   te.embedding
            FROM {TV_SIMGCL} te
            JOIN {T} tr ON tr.track_key = te.track_key
            WHERE te.track_key != ALL($3::text[])
            ORDER BY te.embedding <=> seeds.seed_emb
            LIMIT $4
        ) t
        """,
        fav_keys_found,
        ann_emb_strs,
        list(fav_set),
        fill_per_seed,
    )

    fill_source_seed: dict[str, str] = {}
    seed_meta_map = {r["track_key"]: {"title": r["title"], "artist": r["artist"]} for r in seed_rows}

    for r in fill_rows:
        tk = r["track_key"]
        if tk not in all_embs:
            emb = r["embedding"]
            if isinstance(emb, str):
                emb = json_module.loads(emb)
            all_embs[tk] = np.array(emb, dtype=np.float32)
            row_map[tk] = r
            fill_source_seed[tk] = r["seed_key"]

    elapsed("2. fill 조회")

    # ── 3. 전체 트랙 목록 (찜곡 먼저) ─────────────────────────────────────────
    all_track_keys = list(dict.fromkeys(fav_keys_found + list(fill_source_seed.keys())))
    N = len(all_track_keys)

    emb_arr = np.array([all_embs[tk] for tk in all_track_keys], dtype=np.float32)

    # ── 4. MDS → 2D 좌표 ──────────────────────────────────────────────────────
    from sklearn.manifold import MDS

    if N == 1:
        coords_2d = np.array([[0.5, 0.5]])
    else:
        # 코사인 거리 행렬
        norms = np.linalg.norm(emb_arr, axis=1, keepdims=True)
        normed = emb_arr / np.where(norms > 0, norms, 1.0)
        dist = np.clip(1.0 - normed @ normed.T, 0.0, 2.0).astype(np.float64)
        coords_2d = MDS(
            n_components=2,
            dissimilarity="precomputed",
            random_state=42,
            normalized_stress=False,
            n_init=1,
            max_iter=200,
        ).fit_transform(dist)

    # [0,1] 정규화
    for dim in range(2):
        lo, hi = coords_2d[:, dim].min(), coords_2d[:, dim].max()
        coords_2d[:, dim] = (coords_2d[:, dim] - lo) / (hi - lo + 1e-8)

    elapsed("3. MDS")

    # ── 5. 격자 셀 생성 + Hungarian 매칭 ──────────────────────────────────────
    from scipy.optimize import linear_sum_assignment

    cols = int(np.ceil(np.sqrt(N)))
    rows = int(np.ceil(N / cols))

    # N개 셀 좌표를 [0,1]로 정규화
    cells = [(c, r) for r in range(rows) for c in range(cols)][:N]
    cell_arr = np.array(cells, dtype=np.float64)
    cell_arr[:, 0] /= max(cols - 1, 1)   # col → [0,1]
    cell_arr[:, 1] /= max(rows - 1, 1)   # row → [0,1]

    # 비용 행렬: 트랙 MDS 좌표 ↔ 셀 좌표 유클리드 거리
    cost = np.linalg.norm(
        coords_2d[:, np.newaxis, :] - cell_arr[np.newaxis, :, :],
        axis=2
    )  # (N, N)

    track_ind, cell_ind = linear_sum_assignment(cost)

    elapsed("4. Hungarian")

    # ── 6. 결과 구성 ───────────────────────────────────────────────────────────
    tracks = []
    for ti, ci in zip(track_ind, cell_ind):
        tk = all_track_keys[ti]
        r = row_map.get(tk)
        if r is None:
            continue
        gcol, grow = cells[ci]
        source_key = fill_source_seed.get(tk)
        source_meta = seed_meta_map.get(source_key) if source_key else None

        tracks.append({
            "track_key": tk,
            "title": r["title"],
            "artist": r["artist"],
            "album": r["album"],
            "cover_image_url": r["cover_image_url"],
            "apple_music_id": r.get("apple_music_id"),
            "playlist_count": r["playlist_count"],
            "is_seed": tk in fav_set,
            "is_favorite": tk in favorite_set,
            "is_bridge": False,
            "source_seed_key": source_key,
            "source_seed_title": source_meta["title"] if source_meta else None,
            "source_seed_artist": source_meta["artist"] if source_meta else None,
            "grid_col": gcol,
            "grid_row": grow,
            "x": float(gcol),
            "y": float(grow),
        })

    elapsed("5. 결과 구성")
    logger.info(f"music-map: N={N} grid={cols}×{rows} → {len(tracks)} tracks")

    return {
        "tracks": tracks,
        "seed_count": len(fav_keys_found),
        "fill_count": len(fill_source_seed),
        "total": len(tracks),
    }
