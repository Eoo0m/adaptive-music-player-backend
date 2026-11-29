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
from routes.recommend import _dual_attention_scores, _cosine_sim, DA_WEIGHT, GLOBAL_WEIGHT

logger = logging.getLogger(__name__)
router = APIRouter()


class MusicMapRequest(BaseModel):
    track_keys: List[str]
    favorite_keys: Optional[List[str]] = []
    fill_per_seed: Optional[int] = 10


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
    1. 시드만 MDS → 격자 셀 확정
    2. 필은 interest profile 기반 Dual Attention + Global Pooling 스코어로 선정
       (캐싱된 interest profile 없으면 ANN fallback)
    3. BFS로 시드 주변 배치 + 중심으로 당기기
    """
    if len(request.track_keys) < 1:
        raise HTTPException(status_code=400, detail="트랙을 1개 이상 입력해주세요")
    if len(request.track_keys) > 100:
        raise HTTPException(status_code=400, detail="트랙은 최대 100개까지 입력 가능합니다")

    t0 = time.perf_counter()
    def elapsed(label: str):
        logger.info(f"  [{label}] {(time.perf_counter() - t0) * 1000:.0f}ms")

    pool = await get_db_pool()

    # 1. interest profile 조회 (seed 교체 여부 판단에 먼저 필요)
    cluster_row = None
    if user:
        cluster_row = await pool.fetchrow(
            "SELECT k, medoids, global_embedding, track_keys FROM user_interest_clusters WHERE user_id = $1::uuid",
            user["user_id"]
        )
    has_profile = cluster_row is not None and cluster_row["global_embedding"] is not None
    if has_profile:
        medoids_raw = json_module.loads(cluster_row["medoids"]) if isinstance(cluster_row["medoids"], str) else cluster_row["medoids"]
        medoids = np.array(medoids_raw, dtype=np.float32)
        global_raw = cluster_row["global_embedding"]
        if isinstance(global_raw, str): global_raw = json_module.loads(global_raw)
        global_vec = np.array(global_raw, dtype=np.float32)

    # 찜곡 40개 초과 + interest profile 있으면 fill ANN만 medoid keys로 호출 (지도엔 찜곡 전부 표시)
    use_medoid_ann = len(request.track_keys) > 40 and has_profile
    if use_medoid_ann:
        medoid_keys_raw = cluster_row["track_keys"]
        if isinstance(medoid_keys_raw, str):
            medoid_keys_raw = json_module.loads(medoid_keys_raw)
        ann_seed_keys = list(medoid_keys_raw) if medoid_keys_raw else request.track_keys[:40]
        logger.info(f"music-map: medoid ann mode (favorites={len(request.track_keys)}, ann_seeds={len(ann_seed_keys)})")
    else:
        ann_seed_keys = None  # seed_keys_found 그대로 사용

    elapsed("1. interest profile 조회")

    # 2. 찜곡 전체 조회 (MDS + 지도 표시용)
    seed_rows = await pool.fetch(
        f"""
        SELECT t.track_key::text, t.title::text, t.artist::text, t.album::text,
               t.cover_image_url::text, t.playlist_count, t.apple_music_id::text, te.embedding::text
        FROM {TV_SIMGCL} te
        JOIN {T} t ON t.track_key = te.track_key
        WHERE te.track_key = ANY($1::text[])
        """,
        request.track_keys,
    )

    if not seed_rows:
        raise HTTPException(status_code=404, detail="트랙을 찾을 수 없습니다")
    elapsed("2. seed 조회")

    seed_keys_found = [r["track_key"] for r in seed_rows]
    seed_set = set(seed_keys_found)
    favorite_set = set(request.favorite_keys or [])

    seed_embs = {
        r["track_key"]: np.array(json_module.loads(r["embedding"]), dtype=np.float32)
        for r in seed_rows
    }
    row_map = {r["track_key"]: r for r in seed_rows}

    # 3. fill ANN 후보 조회 — medoid ann 모드면 medoid keys 기준으로만 ANN 호출
    fill_per_seed = max(request.fill_per_seed, 5)
    ann_candidate_per_seed = fill_per_seed * 5 if has_profile else fill_per_seed
    exclude_base = list(seed_set)  # 찜곡 전체가 seed_set이므로 fill에서 자동 제외

    if use_medoid_ann:
        # medoid keys 중 실제 seed에 있는 것만 ANN 대상
        ann_keys = [k for k in ann_seed_keys if k in seed_embs]
        if not ann_keys:
            ann_keys = seed_keys_found[:7]
    else:
        ann_keys = seed_keys_found

    seed_emb_strs = [str(seed_embs[k].tolist()) for k in ann_keys]

    fill_rows = await pool.fetch(
        f"""
        WITH seeds(seed_key, seed_emb) AS (
            SELECT s.seed_key, s.seed_emb::vector
            FROM unnest($1::text[], $2::text[]) AS s(seed_key, seed_emb)
        )
        SELECT DISTINCT ON (seeds.seed_key, t.track_key)
               seeds.seed_key::text,
               t.track_key::text, t.title::text, t.artist::text, t.album::text,
               t.cover_image_url::text, t.playlist_count, t.apple_music_id::text,
               t.embedding,
               (1 - t.dist)::float AS ann_sim
        FROM seeds
        CROSS JOIN LATERAL (
            SELECT te.track_key, tr.title, tr.artist, tr.album, tr.cover_image_url, tr.playlist_count, tr.apple_music_id,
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
        seed_emb_strs,
        exclude_base,
        ann_candidate_per_seed,
    )

    # 시드별 후보 그룹화
    candidates_by_seed = defaultdict(list)
    seen_global = set(seed_set)
    for r in fill_rows:
        tk = r["track_key"]
        sk = r["seed_key"]
        if tk not in seen_global:
            candidates_by_seed[sk].append(r)
        seen_global.add(tk)

    # interest profile 있으면 Dual Attention + Global 리랭킹, 없으면 ANN 순서 그대로
    seen = set(seed_set)
    fill_source_seed = {}
    fill_by_seed = defaultdict(list)

    # fill 배치는 ANN을 호출한 키 기준 (medoid ann 모드면 ann_keys, 아니면 seed_keys_found)
    fill_iter_keys = ann_keys if use_medoid_ann else seed_keys_found
    for sk in fill_iter_keys:
        cands = candidates_by_seed[sk]
        if not cands:
            continue

        if has_profile:
            seed_emb = seed_embs[sk]
            cand_embs_arr = []
            for r in cands:
                emb = r["embedding"]
                if isinstance(emb, str): emb = json_module.loads(emb)
                cand_embs_arr.append(emb)
            cand_embs_arr = np.array(cand_embs_arr, dtype=np.float32)

            da_scores = _dual_attention_scores(seed_emb, cand_embs_arr, medoids)
            global_scores = _cosine_sim(global_vec, cand_embs_arr)
            final_scores = DA_WEIGHT * da_scores + GLOBAL_WEIGHT * global_scores
            order = np.argsort(-final_scores)
            ranked = [cands[i] for i in order]
        else:
            ranked = cands  # ANN 순서 그대로

        for r in ranked[:fill_per_seed]:
            tk = r["track_key"]
            if tk not in seen:
                seen.add(tk)
                fill_by_seed[sk].append(r)
                fill_source_seed[tk] = sk
                row_map[tk] = r

    elapsed("3. fill 조회 + 리랭킹")

    seed_meta_map = {
        r["track_key"]: {"title": r["title"], "artist": r["artist"]}
        for r in seed_rows
    }

    # 3. 시드만 MDS (코사인 거리 기반)
    from sklearn.manifold import MDS

    n_seeds = len(seed_keys_found)
    seed_embs_arr = np.array([seed_embs[k] for k in seed_keys_found], dtype=np.float32)

    if n_seeds == 1:
        seed_coords = {seed_keys_found[0]: (0.5, 0.5)}
    else:
        seed_n = seed_embs_arr / (np.linalg.norm(seed_embs_arr, axis=1, keepdims=True) + 1e-8)
        cos_dist = np.clip(1.0 - seed_n @ seed_n.T, 0, 2).astype(np.float64)
        mds = MDS(n_components=2, dissimilarity="precomputed", random_state=42, normalized_stress=False)
        coords = mds.fit_transform(cos_dist)
        for dim in range(2):
            lo, hi = coords[:, dim].min(), coords[:, dim].max()
            coords[:, dim] = (coords[:, dim] - lo) / (hi - lo + 1e-8)
        seed_coords = {k: tuple(coords[i]) for i, k in enumerate(seed_keys_found)}

    elapsed("4. MDS (시드만)")

    # 4. 시드 UMAP 좌표 → 격자 스냅
    # 시드 간 간격을 fill 수에 비례해 여유있게 확보
    max_fills = max((len(fill_by_seed[sk]) for sk in seed_keys_found), default=0)
    seed_spacing = max(3, int(np.ceil(np.sqrt(max_fills + 1))) + 1)
    GRID_SIZE = seed_spacing * max(int(np.ceil(np.sqrt(n_seeds) * 2)), 2)

    occupied = {}   # (col, row) → track_key
    final_cells = {}  # track_key → (col, row)

    # 시드 배치 (UMAP 좌표 → 격자, 충돌 시 BFS)
    raw_seed_cells = {}
    for sk in seed_keys_found:
        ux, uy = seed_coords[sk]
        c = int(round(ux * (GRID_SIZE - 1)))
        r = int(round(uy * (GRID_SIZE - 1)))
        raw_seed_cells[sk] = (c, r)

    for sk in seed_keys_found:
        c, r = raw_seed_cells[sk]
        if (c, r) not in occupied:
            occupied[(c, r)] = sk
            final_cells[sk] = (c, r)
        else:
            # BFS로 가장 가까운 빈 셀
            found = None
            visited = {(c, r)}
            queue = [(c, r)]
            while queue and not found:
                next_q = []
                for qc, qr in queue:
                    for dc, dr in [(0,1),(1,0),(0,-1),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)]:
                        nc, nr = qc + dc, qr + dr
                        if (nc, nr) not in visited:
                            visited.add((nc, nr))
                            if (nc, nr) not in occupied:
                                found = (nc, nr)
                                break
                            next_q.append((nc, nr))
                    if found:
                        break
                queue = next_q
            pos = found or (max(p[0] for p in occupied) + 1, 0)
            occupied[pos] = sk
            final_cells[sk] = pos

    elapsed("5. 시드 격자 배치")

    # 5. fill을 소속 시드 주변 BFS로 배치
    # 시드와 유사도 높은 fill부터 배치 (가까운 셀 먼저 차지)
    for sk in fill_iter_keys:
        sc, sr = final_cells[sk]
        fills = fill_by_seed[sk]

        # DB에서 이미 유사도 순으로 반환됨
        fills_sorted = fills

        # BFS 큐: 시드 셀 인접부터 탐색
        bfs_visited = set(occupied.keys())
        bfs_queue = []
        for dc, dr in [(0,1),(1,0),(0,-1),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)]:
            nc, nr = sc + dc, sr + dr
            if (nc, nr) not in bfs_visited:
                bfs_queue.append((nc, nr))
                bfs_visited.add((nc, nr))

        for fill_row in fills_sorted:
            tk = fill_row["track_key"]
            # BFS에서 빈 셀 찾기
            while bfs_queue:
                pos = bfs_queue.pop(0)
                if pos not in occupied:
                    occupied[pos] = tk
                    final_cells[tk] = pos
                    # 이 셀 인접 셀을 큐에 추가
                    for dc, dr in [(0,1),(1,0),(0,-1),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)]:
                        np_ = (pos[0] + dc, pos[1] + dr)
                        if np_ not in bfs_visited:
                            bfs_visited.add(np_)
                            bfs_queue.append(np_)
                    break
            else:
                # fallback
                max_c = max(p[0] for p in occupied) + 1
                occupied[(max_c, 0)] = tk
                final_cells[tk] = (max_c, 0)

    elapsed("6. fill 시드 주변 배치")

    # 6. 빈 행·열 압축
    used_cols = sorted(set(c for c, r in final_cells.values()))
    used_rows = sorted(set(r for c, r in final_cells.values()))
    col_remap = {c: i for i, c in enumerate(used_cols)}
    row_remap = {r: i for i, r in enumerate(used_rows)}
    for tk in final_cells:
        c, r = final_cells[tk]
        final_cells[tk] = (col_remap[c], row_remap[r])

    elapsed("7. 빈 행·열 압축")

    # 7. 중심으로 당기기
    for iteration in range(30):
        moved = False
        occupied_set = set(final_cells.values())
        all_pos = list(final_cells.values())
        cx = sum(p[0] for p in all_pos) / len(all_pos)
        cy = sum(p[1] for p in all_pos) / len(all_pos)

        order = sorted(final_cells.keys(), key=lambda tk: -(
            (final_cells[tk][0] - cx) ** 2 + (final_cells[tk][1] - cy) ** 2
        ))

        for tk in order:
            c, r = final_cells[tk]
            dc = cx - c
            dr = cy - r
            if (dc ** 2 + dr ** 2) ** 0.5 < 0.5:
                continue

            steps = []
            if abs(dc) >= abs(dr):
                steps.append((int(round(dc / abs(dc))), 0))
                if abs(dr) > 0.3:
                    steps.append((0, int(round(dr / abs(dr)))))
            else:
                steps.append((0, int(round(dr / abs(dr)))))
                if abs(dc) > 0.3:
                    steps.append((int(round(dc / abs(dc))), 0))

            for sc, sr in steps:
                nc, nr = c + sc, r + sr
                if (nc, nr) not in occupied_set:
                    occupied_set.discard((c, r))
                    occupied_set.add((nc, nr))
                    final_cells[tk] = (nc, nr)
                    moved = True
                    break

        if not moved:
            logger.info(f"  중심 압축 수렴: {iteration + 1}회")
            break

    elapsed("8. 중심으로 당기기")

    # 8. 결과 구성
    all_keys = list(seed_keys_found) + [tk for tk in fill_source_seed]
    tracks = []
    for tk in all_keys:
        row = row_map[tk]
        is_seed = tk in seed_set
        source_key = fill_source_seed.get(tk)
        source_meta = seed_meta_map.get(source_key) if source_key else None
        gcol, grow = final_cells.get(tk, (0, 0))

        tracks.append({
            "track_key": tk,
            "title": row["title"],
            "artist": row["artist"],
            "album": row["album"],
            "cover_image_url": row["cover_image_url"],
            "apple_music_id": row.get("apple_music_id"),
            "playlist_count": row["playlist_count"],
            "is_seed": is_seed,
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

    elapsed("9. 결과 구성")
    logger.info(
        f"music-map: {n_seeds} seeds, {len(fill_source_seed)} fills → total={len(tracks)}"
    )

    return {
        "tracks": tracks,
        "seed_count": n_seeds,
        "fill_count": len(fill_source_seed),
        "total": len(tracks),
    }
