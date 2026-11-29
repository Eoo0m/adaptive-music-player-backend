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
    seed_set = fav_set

    # ── 헬퍼 ──────────────────────────────────────────────────────────────────
    from sklearn.manifold import MDS
    from scipy.optimize import linear_sum_assignment
    import heapq

    def _run_mds(emb_arr: np.ndarray) -> np.ndarray:
        """코사인 거리 MDS → [0,1] 정규화 2D 좌표"""
        if len(emb_arr) == 1:
            return np.array([[0.5, 0.5]])
        n = emb_arr / (np.linalg.norm(emb_arr, axis=1, keepdims=True) + 1e-8)
        dist = np.clip(1.0 - n @ n.T, 0, 2).astype(np.float64)
        coords = MDS(n_components=2, dissimilarity="precomputed",
                     random_state=42, normalized_stress=False).fit_transform(dist)
        for dim in range(2):
            lo, hi = coords[:, dim].min(), coords[:, dim].max()
            coords[:, dim] = (coords[:, dim] - lo) / (hi - lo + 1e-8)
        return coords

    # ── Step 4: 클러스터 구성 ─────────────────────────────────────────────────
    # has_profile: medoid 임베딩으로 각 트랙 귀속 클러스터 결정
    # no profile: 단일 클러스터

    all_track_keys = list(dict.fromkeys(
        fav_keys_found + [
            r["track_key"] for sk in ann_keys for r in fill_by_ann[sk]
            if r["track_key"] not in fav_set and r["track_key"] in all_embs
        ]
    ))
    N = len(all_track_keys)

    if has_profile:
        k = int(cluster_row["k"])
        # medoid_vectors는 이제 클러스터당 최대 3개 (interest_profile 변경 반영)
        # cluster_id: medoid index // MAX_KEYS_PER_CLUSTER
        MAX_KEYS_PER_CLUSTER = 3
        n_medoid_vecs = len(medoids)  # k * (1~3)개
        # medoid_keys (track_keys)와 같은 순서로 클러스터 id 매핑
        medoid_track_keys_raw = cluster_row["track_keys"]
        if isinstance(medoid_track_keys_raw, str):
            medoid_track_keys_raw = json_module.loads(medoid_track_keys_raw)
        medoid_track_keys_list = list(medoid_track_keys_raw or [])
        # 각 medoid vec의 클러스터 id = index // MAX_KEYS_PER_CLUSTER
        medoid_vec_cluster = [i // MAX_KEYS_PER_CLUSTER for i in range(n_medoid_vecs)]
        # 클러스터별 대표 medoid vec (첫 번째 = centroid에 가장 가까운 것)
        cluster_rep_emb = {}  # cluster_id → np.ndarray (64d)
        for ci in range(k):
            idxs = [i for i, c in enumerate(medoid_vec_cluster) if c == ci]
            if idxs:
                cluster_rep_emb[ci] = medoids[idxs[0]]

        # 각 트랙을 가장 가까운 medoid vec에 귀속 → 클러스터 id
        medoid_norms = np.linalg.norm(medoids, axis=1) + 1e-8
        track_cluster: dict[str, int] = {}
        for tk in all_track_keys:
            emb = all_embs[tk]
            sims = medoids @ emb / (medoid_norms * (np.linalg.norm(emb) + 1e-8))
            best_vec_idx = int(np.argmax(sims))
            track_cluster[tk] = medoid_vec_cluster[best_vec_idx]

        clusters: dict[int, list] = defaultdict(list)
        for tk in all_track_keys:
            clusters[track_cluster[tk]].append(tk)
        cluster_ids = list(range(k))
        # MDS용 클러스터 중심 임베딩: 클러스터별 첫 medoid vec
        cluster_center_embs = np.array(
            [cluster_rep_emb.get(ci, medoids[0]) for ci in cluster_ids],
            dtype=np.float32
        )
    else:
        k = 1
        cluster_ids = [0]
        clusters = {0: list(all_track_keys)}
        track_cluster = {tk: 0 for tk in all_track_keys}
        cluster_center_embs = np.array(
            [all_embs[fav_keys_found[0]]] if fav_keys_found else [np.zeros(64, dtype=np.float32)],
            dtype=np.float32
        )

    elapsed("4. 클러스터 구성")

    # ── Step 5: Medoid MDS → 클러스터 중심 2D 좌표 ───────────────────────────
    cluster_coords_2d = _run_mds(cluster_center_embs)  # (k, 2)
    elapsed("5. Medoid MDS")

    # ── Step 6: 밀집 격자 + Capacity-constrained Voronoi ─────────────────────
    # N개 트랙 → cols×rows 직사각형 (빈 셀 없음)
    cols = int(np.ceil(np.sqrt(N)))
    rows = int(np.ceil(N / cols))
    all_cells = [(c, r) for r in range(rows) for c in range(cols)][:N]
    cell_set = set(all_cells)

    # 클러스터 중심 셀 (MDS 좌표 → 격자)
    # MDS 좌표를 그대로 쓰면 k=2일 때 양 끝으로 벌어지므로, 중심 범위를 제한
    cluster_capacity = {ci: len(clusters[ci]) for ci in cluster_ids}
    cluster_center_cell: dict[int, tuple] = {}
    used_centers: set[tuple] = set()

    # 클러스터 중심 간 최대 거리 = 격자 크기의 절반 (너무 멀어지지 않도록)
    max_center_span_c = max(1, cols // 2)
    max_center_span_r = max(1, rows // 2)
    # 중심 범위: 격자 1/4 ~ 3/4 사이로 제한
    center_range_c = (cols // 4, cols - 1 - cols // 4)
    center_range_r = (rows // 4, rows - 1 - rows // 4)

    for ci in cluster_ids:
        ux, uy = cluster_coords_2d[ci]
        gc = int(round(center_range_c[0] + ux * (center_range_c[1] - center_range_c[0])))
        gr = int(round(center_range_r[0] + uy * (center_range_r[1] - center_range_r[0])))
        gc = max(0, min(cols - 1, gc))
        gr = max(0, min(rows - 1, gr))
        # 충돌 시 나선형 탐색
        if (gc, gr) not in used_centers:
            cluster_center_cell[ci] = (gc, gr)
            used_centers.add((gc, gr))
        else:
            found = None
            for radius in range(1, max(cols, rows) * 2):
                for dc in range(-radius, radius + 1):
                    for dr in range(-radius, radius + 1):
                        if abs(dc) != radius and abs(dr) != radius:
                            continue
                        nc, nr = gc + dc, gr + dr
                        if 0 <= nc < cols and 0 <= nr < rows and (nc, nr) not in used_centers:
                            found = (nc, nr)
                            break
                    if found:
                        break
                if found:
                    break
            cluster_center_cell[ci] = found or (gc, gr)
            used_centers.add(cluster_center_cell[ci])

    # Capacity-constrained Voronoi BFS
    # 각 클러스터가 capacity만큼 셀 확보, 클러스터 영역은 연결됨(BFS 특성)
    cluster_cells: dict[int, list[tuple]] = {ci: [] for ci in cluster_ids}
    cell_owner: dict[tuple, int] = {}
    remaining = {ci: cluster_capacity[ci] for ci in cluster_ids}

    pq: list = []
    in_pq: set[tuple] = set()
    DIRS4 = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    for ci in cluster_ids:
        cc = cluster_center_cell[ci]
        if cc in cell_set:
            heapq.heappush(pq, (0, ci, cc[0], cc[1]))
            in_pq.add(cc)

    while pq:
        dist, ci, c, r = heapq.heappop(pq)
        if (c, r) in cell_owner or (c, r) not in cell_set or remaining[ci] <= 0:
            continue
        cell_owner[(c, r)] = ci
        cluster_cells[ci].append((c, r))
        remaining[ci] -= 1
        for dc, dr in DIRS4:
            nc, nr = c + dc, r + dr
            if (nc, nr) in cell_set and (nc, nr) not in cell_owner and (nc, nr) not in in_pq:
                in_pq.add((nc, nr))
                heapq.heappush(pq, (dist + 1, ci, nc, nr))

    # 미배정 셀 → 가장 가까운 클러스터 중심에 귀속
    for cell in all_cells:
        if cell not in cell_owner:
            best_ci = min(cluster_ids, key=lambda ci: (
                abs(cell[0] - cluster_center_cell[ci][0]) + abs(cell[1] - cluster_center_cell[ci][1])
            ))
            cell_owner[cell] = best_ci
            cluster_cells[best_ci].append(cell)

    elapsed("6. Capacity-constrained Voronoi")

    # ── Step 7: 클러스터 내부 MDS + Hungarian 매칭 ────────────────────────────
    final_cells: dict[str, tuple] = {}

    for ci in cluster_ids:
        tks = clusters[ci]
        cells = cluster_cells[ci]
        if not tks:
            continue
        if not cells:
            # fallback: 격자 끝에 붙이기
            for i, tk in enumerate(tks):
                final_cells[tk] = (cols + i, 0)
            continue
        if len(tks) == 1:
            final_cells[tks[0]] = cells[0]
            continue

        # 클러스터 내부 MDS (트랙 임베딩 기반)
        emb_arr = np.array([all_embs[tk] for tk in tks], dtype=np.float32)
        internal_coords = _run_mds(emb_arr)  # (n_t, 2)

        # 셀 좌표 정규화
        cell_arr = np.array(cells, dtype=np.float64)
        for dim in range(2):
            lo, hi = cell_arr[:, dim].min(), cell_arr[:, dim].max()
            cell_arr[:, dim] = (cell_arr[:, dim] - lo) / (hi - lo + 1e-8)

        n_t, n_c = len(tks), len(cells)
        # Hungarian: 비용 = MDS 좌표 ↔ 셀 좌표 유클리드 거리
        cost = np.linalg.norm(
            internal_coords[:, np.newaxis, :] - cell_arr[np.newaxis, :, :], axis=2
        )  # (n_t, n_c)
        row_ind, col_ind = linear_sum_assignment(cost)
        for ti, ci2 in zip(row_ind, col_ind):
            final_cells[tks[ti]] = cells[ci2]

        # Hungarian은 min(n_t, n_c)개만 매칭 → 남은 트랙 fallback
        matched = set(row_ind)
        extra_cells = [cells[j] for j in range(n_c) if j not in set(col_ind)]
        for i, tk in enumerate(tks):
            if i not in matched:
                if extra_cells:
                    final_cells[tk] = extra_cells.pop(0)
                else:
                    final_cells[tk] = (cols + len(final_cells), 0)

    elapsed("7. 클러스터 내부 MDS + Hungarian")

    # ── 결과 구성 ──────────────────────────────────────────────────────────────
    all_keys = list(final_cells.keys())
    # 0-based 정규화
    min_gcol = min(c for c, r in final_cells.values()) if final_cells else 0
    min_grow = min(r for c, r in final_cells.values()) if final_cells else 0
    tracks = []
    for tk in all_keys:
        row = row_map.get(tk)
        if row is None:
            continue
        is_seed = tk in seed_set
        source_key = fill_source_seed.get(tk)
        source_meta = seed_meta_map.get(source_key) if source_key else None
        gcol, grow = final_cells.get(tk, (0, 0))
        gcol -= min_gcol
        grow -= min_grow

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

    elapsed("8. 결과 구성")
    n_fav = len(fav_keys_found)
    logger.info(
        f"music-map: {n_fav} favs, {len(fill_source_seed)} fills, {k} clusters → total={len(tracks)}"
    )

    return {
        "tracks": tracks,
        "seed_count": n_fav,
        "fill_count": len(fill_source_seed),
        "total": len(tracks),
    }
