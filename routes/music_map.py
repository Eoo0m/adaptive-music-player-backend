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

    elapsed("1. interest profile 조회")

    # 2. 찜곡 전체 조회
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
    elapsed("2. 찜곡 조회")

    fav_keys_found = [r["track_key"] for r in seed_rows]
    fav_set = set(fav_keys_found)
    favorite_set = set(request.favorite_keys or [])

    all_embs = {
        r["track_key"]: np.array(json_module.loads(r["embedding"]), dtype=np.float32)
        for r in seed_rows
    }
    row_map = {r["track_key"]: r for r in seed_rows}

    # 3. fill ANN 조회 — medoid keys 기준으로 호출 (없으면 찜곡 전체)
    fill_per_seed = max(request.fill_per_seed, 5)

    if has_profile:
        medoid_keys_raw = cluster_row["track_keys"]
        if isinstance(medoid_keys_raw, str):
            medoid_keys_raw = json_module.loads(medoid_keys_raw)
        ann_keys = [k for k in (medoid_keys_raw or []) if k in all_embs]
        if not ann_keys:
            ann_keys = fav_keys_found[:7]
        ann_candidate_per_seed = fill_per_seed * 5
        logger.info(f"music-map: medoid ann mode (favorites={len(fav_keys_found)}, ann_seeds={len(ann_keys)})")
    else:
        ann_keys = fav_keys_found
        ann_candidate_per_seed = fill_per_seed

    ann_emb_strs = [str(all_embs[k].tolist()) for k in ann_keys]
    exclude_base = list(fav_set)  # 찜곡은 fill 제외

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
        ann_emb_strs,
        exclude_base,
        ann_candidate_per_seed,
    )

    # fill 후보 그룹화 + 리랭킹
    candidates_by_ann = defaultdict(list)
    seen_global = set(fav_set)
    for r in fill_rows:
        tk = r["track_key"]
        sk = r["seed_key"]
        if tk not in seen_global:
            candidates_by_ann[sk].append(r)
        seen_global.add(tk)

    fill_by_ann = defaultdict(list)
    fill_source_seed = {}
    seen_fill = set(fav_set)

    for sk in ann_keys:
        cands = candidates_by_ann[sk]
        if not cands:
            continue
        if has_profile:
            seed_emb = all_embs[sk]
            cand_embs_arr = np.array([
                json_module.loads(r["embedding"]) if isinstance(r["embedding"], str) else r["embedding"]
                for r in cands
            ], dtype=np.float32)
            da_scores = _dual_attention_scores(seed_emb, cand_embs_arr, medoids)
            global_scores = _cosine_sim(global_vec, cand_embs_arr)
            order = np.argsort(-(DA_WEIGHT * da_scores + GLOBAL_WEIGHT * global_scores))
            ranked = [cands[i] for i in order]
        else:
            ranked = cands
        for r in ranked[:fill_per_seed]:
            tk = r["track_key"]
            if tk not in seen_fill:
                seen_fill.add(tk)
                fill_by_ann[sk].append(r)
                fill_source_seed[tk] = sk
                row_map[tk] = r
                all_embs[tk] = np.array(
                    json_module.loads(r["embedding"]) if isinstance(r["embedding"], str) else r["embedding"],
                    dtype=np.float32
                )

    elapsed("3. fill 조회 + 리랭킹")

    seed_meta_map = {r["track_key"]: {"title": r["title"], "artist": r["artist"]} for r in seed_rows}

    # 4. MDS — interest profile 있으면 medoid 임베딩 k개만, 없으면 찜곡 전체
    from sklearn.manifold import MDS
    import heapq
    DIRS = [(0,1),(1,0),(0,-1),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)]

    if has_profile:
        # medoid 임베딩으로 클러스터 중심 좌표 결정
        k = int(cluster_row["k"])
        mds_embs = medoids  # shape (k, 64)
        mds_keys = [f"__medoid_{i}__" for i in range(k)]
    else:
        mds_embs = np.array([all_embs[k] for k in fav_keys_found], dtype=np.float32)
        mds_keys = fav_keys_found

    n_mds = len(mds_keys)
    if n_mds == 1:
        mds_coords = {mds_keys[0]: (0.5, 0.5)}
    else:
        mds_n = mds_embs / (np.linalg.norm(mds_embs, axis=1, keepdims=True) + 1e-8)
        cos_dist = np.clip(1.0 - mds_n @ mds_n.T, 0, 2).astype(np.float64)
        mds = MDS(n_components=2, dissimilarity="precomputed", random_state=42, normalized_stress=False)
        coords = mds.fit_transform(cos_dist)
        for dim in range(2):
            lo, hi = coords[:, dim].min(), coords[:, dim].max()
            coords[:, dim] = (coords[:, dim] - lo) / (hi - lo + 1e-8)
        mds_coords = {mds_keys[i]: tuple(coords[i]) for i in range(n_mds)}

    elapsed("4. MDS")

    # 5. 격자 앵커 배치
    # has_profile: medoid k개가 앵커 → 찜곡+fill이 가장 가까운 medoid 클러스터에 귀속
    # no profile: 찜곡이 직접 MDS 좌표로 배치

    # 앵커 간 간격 — 클러스터당 트랙 수에 비례
    if has_profile:
        cluster_size = (len(fav_keys_found) + len(fill_source_seed)) // max(k, 1)
        anchor_spacing = max(4, int(np.ceil(np.sqrt(cluster_size + 1))) + 2)
    else:
        anchor_spacing = 2

    GRID_SIZE = max(20, n_mds * anchor_spacing * 2)

    occupied = {}
    final_cells = {}

    # 앵커 배치
    anchor_positions = {}
    for mk in mds_keys:
        ux, uy = mds_coords[mk]
        c = int(round(ux * (GRID_SIZE - 1)))
        r = int(round(uy * (GRID_SIZE - 1)))
        # 충돌 시 BFS
        if (c, r) not in occupied:
            occupied[(c, r)] = mk
            anchor_positions[mk] = (c, r)
        else:
            visited = {(c, r)}
            queue = [(c, r)]
            found = None
            while queue and not found:
                next_q = []
                for qc, qr in queue:
                    for dc, dr in DIRS:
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
            occupied[pos] = mk
            anchor_positions[mk] = pos

    elapsed("5. 앵커 격자 배치")

    # 6. 찜곡 + fill → 앵커 Voronoi BFS로 조밀하게 배치
    # has_profile: 찜곡은 가장 가까운 medoid에 귀속
    # no profile: 찜곡이 앵커 자체 → final_cells에 직접 기록

    if has_profile:
        # 각 찜곡을 가장 가까운 medoid에 귀속
        fav_by_cluster = defaultdict(list)
        for fk in fav_keys_found:
            emb = all_embs[fk]
            sims = medoids @ emb / (np.linalg.norm(medoids, axis=1) * np.linalg.norm(emb) + 1e-8)
            best_cluster = int(np.argmax(sims))
            fav_by_cluster[mds_keys[best_cluster]].append(fk)

        # fill도 ann_key → medoid index 매핑
        fill_by_cluster = defaultdict(list)
        for sk in ann_keys:
            # ann_key가 찜곡이므로 그 찜곡의 클러스터를 찾음
            if sk in all_embs:
                emb = all_embs[sk]
                sims = medoids @ emb / (np.linalg.norm(medoids, axis=1) * np.linalg.norm(emb) + 1e-8)
                best_cluster = mds_keys[int(np.argmax(sims))]
            else:
                best_cluster = mds_keys[0]
            for r in fill_by_ann[sk]:
                fill_by_cluster[best_cluster].append(r)

        # 클러스터별 배정 대기열: [찜곡 track_key들, fill row들]
        cluster_fav_queue = {mk: list(fav_by_cluster[mk]) for mk in mds_keys}
        cluster_fill_queue = {mk: list(fill_by_cluster[mk]) for mk in mds_keys}

        pq = []
        bfs_cell_owner = {}
        for mk in mds_keys:
            ac, ar = anchor_positions[mk]
            for dc, dr in DIRS:
                nc, nr = ac + dc, ar + dr
                if (nc, nr) not in occupied and (nc, nr) not in bfs_cell_owner:
                    bfs_cell_owner[(nc, nr)] = mk
                    heapq.heappush(pq, (1, mk, nc, nr))

        while pq:
            dist, mk, c, r = heapq.heappop(pq)
            if (c, r) in occupied:
                continue
            # 찜곡 먼저, 없으면 fill
            fq = cluster_fav_queue.get(mk, [])
            fillq = cluster_fill_queue.get(mk, [])
            if fq:
                tk = fq.pop(0)
                occupied[(c, r)] = tk
                final_cells[tk] = (c, r)
            elif fillq:
                fill_r = fillq.pop(0)
                tk = fill_r["track_key"]
                occupied[(c, r)] = tk
                final_cells[tk] = (c, r)
            else:
                pass  # 셀 확장만

            for dc, dr in DIRS:
                nc2, nr2 = c + dc, r + dr
                if (nc2, nr2) not in occupied and (nc2, nr2) not in bfs_cell_owner:
                    bfs_cell_owner[(nc2, nr2)] = mk
                    heapq.heappush(pq, (dist + 1, mk, nc2, nr2))

        # final_cells에 없는 찜곡 fallback (클러스터 없는 경우)
        for fk in fav_keys_found:
            if fk not in final_cells:
                max_c = max((p[0] for p in occupied), default=0) + 1
                occupied[(max_c, 0)] = fk
                final_cells[fk] = (max_c, 0)

        seed_set = fav_set  # is_seed 판단용

    else:
        # no profile: 찜곡 = 앵커, final_cells에 직접 기록
        for mk in mds_keys:
            final_cells[mk] = anchor_positions[mk]

        seed_set = fav_set

        # fill BFS — 찜곡 주변 Voronoi
        fill_queue_by_fav = {fk: list(fill_by_ann.get(fk, [])) for fk in fav_keys_found}
        pq = []
        bfs_cell_owner = {}
        for fk in fav_keys_found:
            fc, fr = final_cells[fk]
            for dc, dr in DIRS:
                nc, nr = fc + dc, fr + dr
                if (nc, nr) not in occupied and (nc, nr) not in bfs_cell_owner:
                    bfs_cell_owner[(nc, nr)] = fk
                    heapq.heappush(pq, (1, fk, nc, nr))

        while pq:
            dist, fk, c, r = heapq.heappop(pq)
            if (c, r) in occupied:
                continue
            fillq = fill_queue_by_fav.get(fk, [])
            if fillq:
                fill_r = fillq.pop(0)
                tk = fill_r["track_key"]
                occupied[(c, r)] = tk
                final_cells[tk] = (c, r)
            for dc, dr in DIRS:
                nc2, nr2 = c + dc, r + dr
                if (nc2, nr2) not in occupied and (nc2, nr2) not in bfs_cell_owner:
                    bfs_cell_owner[(nc2, nr2)] = fk
                    heapq.heappush(pq, (dist + 1, fk, nc2, nr2))

    elapsed("6. Voronoi BFS 배치")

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

    # 8. 결과 구성 (final_cells에 있는 트랙만, medoid 앵커 제외)
    all_keys = [tk for tk in final_cells if not tk.startswith("__medoid_")]
    tracks = []
    for tk in all_keys:
        row = row_map.get(tk)
        if row is None:
            continue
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
    n_fav = len(fav_keys_found)
    logger.info(
        f"music-map: {n_fav} favs, {len(fill_source_seed)} fills → total={len(tracks)}"
    )

    return {
        "tracks": tracks,
        "seed_count": n_fav,
        "fill_count": len(fill_source_seed),
        "total": len(tracks),
    }
