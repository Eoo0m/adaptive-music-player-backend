import json as json_module
import logging
import time
from collections import defaultdict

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


# ── SOM ───────────────────────────────────────────────────────────────────────

def _som_train(data: np.ndarray, cols: int, rows: int,
               epochs: int = 150, lr0: float = 0.5, sigma0: float = None,
               batch_size: int = 8) -> np.ndarray:
    """
    Self-Organizing Map 직접 구현 (미니배치).
    data: (N, D) L2-정규화된 임베딩
    returns: weights (rows, cols, D)
    """
    N, D = data.shape
    RC = rows * cols
    if sigma0 is None:
        sigma0 = max(cols, rows) / 2.0

    rng = np.random.default_rng(42)
    idx = rng.choice(N, size=RC, replace=(N < RC))
    weights = data[idx].reshape(RC, D).astype(np.float32)

    # 셀 좌표 (flat)
    gr = (np.arange(RC) // cols).astype(np.float32)
    gc = (np.arange(RC) % cols).astype(np.float32)

    for t in range(epochs):
        progress = t / max(epochs - 1, 1)
        lr = float(lr0 * np.exp(-3.0 * progress))
        sigma2 = float((sigma0 * np.exp(-3.0 * progress) + 0.5) ** 2 * 2)

        order = rng.permutation(N)
        for start in range(0, N, batch_size):
            batch = data[order[start:start + batch_size]]  # (B, D)
            sims = batch @ weights.T  # (B, RC)
            bmu_idxs = sims.argmax(axis=1)  # (B,)
            b_lr = lr / len(batch)
            for b_i, bmu_idx in enumerate(bmu_idxs):
                bmu_r, bmu_c = int(bmu_idx) // cols, int(bmu_idx) % cols
                dist2 = (gr - bmu_r) ** 2 + (gc - bmu_c) ** 2
                h = np.exp(-dist2 / sigma2).astype(np.float32)
                weights += b_lr * h[:, np.newaxis] * (batch[b_i] - weights)

        # 에폭 끝에 L2 정규화
        norms = np.linalg.norm(weights, axis=1, keepdims=True)
        weights /= np.where(norms > 0, norms, 1.0)

    return weights.reshape(rows, cols, D)


def _som_assign(data: np.ndarray, weights: np.ndarray) -> list[tuple[int, int]]:
    """
    각 데이터 포인트의 BMU (row, col) 반환.
    """
    rows, cols, D = weights.shape
    w_flat = weights.reshape(-1, D)
    assignments = []
    for x in data:
        sims = w_flat @ x
        bmu_idx = int(np.argmax(sims))
        bmu_r, bmu_c = divmod(bmu_idx, cols)
        assignments.append((bmu_r, bmu_c))
    return assignments


def _resolve_collisions(assignments: list[tuple[int, int]],
                        weights: np.ndarray,
                        data: np.ndarray,
                        priority_mask: list[bool]) -> list[tuple[int, int]]:
    """
    BMU 충돌 해결: priority_mask=True인 트랙(찜곡) 먼저 배정,
    나머지는 가장 가까운 빈 셀로.
    """
    rows, cols, D = weights.shape
    all_cells = {(r, c) for r in range(rows) for c in range(cols)}
    occupied: dict[tuple, int] = {}  # cell → track_idx
    result = [None] * len(assignments)

    # 1패스: 찜곡 먼저
    for i, (r, c) in enumerate(assignments):
        if not priority_mask[i]:
            continue
        if (r, c) not in occupied:
            occupied[(r, c)] = i
            result[i] = (r, c)
        else:
            # 충돌: 나선형으로 가장 가까운 빈 셀
            cell = _nearest_free(r, c, occupied, rows, cols)
            occupied[cell] = i
            result[i] = cell

    # 2패스: fill 곡
    for i, (r, c) in enumerate(assignments):
        if priority_mask[i]:
            continue
        if (r, c) not in occupied:
            occupied[(r, c)] = i
            result[i] = (r, c)
        else:
            cell = _nearest_free(r, c, occupied, rows, cols)
            occupied[cell] = i
            result[i] = cell

    return result


def _nearest_free(r: int, c: int, occupied: dict, rows: int, cols: int) -> tuple[int, int]:
    """나선형 탐색으로 가장 가까운 빈 셀 반환."""
    for radius in range(1, rows + cols):
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if abs(dr) != radius and abs(dc) != radius:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in occupied:
                    return (nr, nc)
    # fallback (거의 발생 안 함)
    for nr in range(rows):
        for nc in range(cols):
            if (nr, nc) not in occupied:
                return (nr, nc)
    return (0, 0)


# ── API ───────────────────────────────────────────────────────────────────────

@router.get("/top-tracks")
async def top_tracks(limit: int = 10):
    """저장수 높은 트랙 반환 (찜이 없을 때 취향 지도 seed용)"""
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
    SOM 기반 취향 지도.
    1. 찜곡 + fill 곡 임베딩 수집
    2. SOM 학습 (cols × rows 격자)
    3. 찜곡 우선 BMU 배정 → fill 곡은 나머지 셀
    4. grid_col / grid_row 반환
    """
    if len(request.track_keys) < 1:
        raise HTTPException(status_code=400, detail="트랙을 1개 이상 입력해주세요")
    if len(request.track_keys) > 100:
        raise HTTPException(status_code=400, detail="트랙은 최대 100개까지 입력 가능합니다")

    t0 = time.perf_counter()
    def elapsed(label: str):
        logger.info(f"  [{label}] {(time.perf_counter() - t0) * 1000:.0f}ms")

    pool = await get_db_pool()

    # 1. 찜곡 조회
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
        emb = json_module.loads(r["embedding"]) if isinstance(r["embedding"], str) else r["embedding"]
        all_embs[r["track_key"]] = np.array(emb, dtype=np.float32)
        row_map[r["track_key"]] = r

    # 2. fill ANN 조회
    fill_per_seed = max(request.fill_per_seed, 5)
    ann_keys = fav_keys_found
    ann_emb_strs = [str(all_embs[k].tolist()) for k in ann_keys]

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
                   te.embedding,
                   te.embedding <=> seeds.seed_emb AS dist
            FROM {TV_SIMGCL} te
            JOIN {T} tr ON tr.track_key = te.track_key
            WHERE te.track_key != ALL($3::text[])
            ORDER BY te.embedding <=> seeds.seed_emb
            LIMIT $4
        ) t
        """,
        ann_keys,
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

    # 3. 전체 트랙 목록 (찜곡 먼저)
    all_track_keys = list(dict.fromkeys(fav_keys_found + list(fill_source_seed.keys())))
    N = len(all_track_keys)

    # L2 정규화
    emb_arr = np.array([all_embs[tk] for tk in all_track_keys], dtype=np.float32)
    norms = np.linalg.norm(emb_arr, axis=1, keepdims=True)
    emb_arr = emb_arr / np.where(norms > 0, norms, 1.0)

    # 4. 격자 크기 결정
    cols = int(np.ceil(np.sqrt(N)))
    rows = int(np.ceil(N / cols))

    elapsed("3. 준비 완료")

    # 5. SOM 학습
    epochs = 150
    weights = _som_train(emb_arr, cols=cols, rows=rows, epochs=epochs)
    elapsed("4. SOM 학습")

    # 6. BMU 배정
    raw_assignments = _som_assign(emb_arr, weights)
    priority_mask = [tk in fav_set for tk in all_track_keys]
    final_assignments = _resolve_collisions(raw_assignments, weights, emb_arr, priority_mask)
    elapsed("5. BMU 배정")

    # 7. 결과 구성
    tracks = []
    for i, tk in enumerate(all_track_keys):
        r = row_map.get(tk)
        if r is None or final_assignments[i] is None:
            continue
        grow, gcol = final_assignments[i]  # SOM은 (row, col) 순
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

    elapsed("6. 결과 구성")
    logger.info(f"music-map SOM: N={N} grid={cols}×{rows} epochs={epochs} → {len(tracks)} tracks")

    return {
        "tracks": tracks,
        "seed_count": len(fav_keys_found),
        "fill_count": len(fill_source_seed),
        "total": len(tracks),
    }
