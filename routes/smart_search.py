"""
/smart-search: 의도 파악 후 엔티티 + 무드 결과 동시 반환

흐름:
1. OpenAI 임베딩 1번 (3072d)
2. Intent Classifier → mood 여부 판정 (동기, CPU, ~1ms)
3. CLIP 프로젝션 (동기, CPU, ~1ms)
4. asyncio.gather:
   - 엔티티 검색: trigram 텍스트 쿼리 (항상 실행)
   - 무드 검색: projected_embedding ANN + MMR (mood일 때만)
5. 통합 반환
"""

import asyncio
import json as json_module
import logging
import numpy as np
import torch
import torch.nn.functional as F

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from database import get_db_pool, fetch_clip_ann
from config import T, TV_CLIP
from models import playlist_clip_model, intent_classifier, INTENT_THRESHOLD, device
from utils import get_openai_embedding_with_retry, mmr_rerank
from telemetry import elapsed_ms, get_request_id, now_ms


_ENTITY_SELECT = f"""
    SELECT id, track_key::text, title::text, artist::text, album::text, release_year,
           playlist_count, cover_image_url::text, apple_music_id::text,
           similarity(lower(title || ' ' || artist), lower($1))::float AS similarity,
           (strpos(replace(lower(title), ' ', ''), $2) > 0
            OR replace(lower(artist), ' ', '') LIKE $2 || '%') AS exact
    FROM {T}
"""
_ENTITY_ORDER = "ORDER BY exact DESC, playlist_count DESC NULLS LAST, id LIMIT $3"


async def search_tracks_by_title_raw(query_text: str, match_count: int = 10):
    """제목·가수 기반 트랙 검색 (raw SQL) — 띄어쓰기 무시

    1차 (빠름): 띄어쓰기 뺀 "곡명+가수" 안에 띄어쓰기 뺀 검색어가 들어있나 (word_similarity %>, 기준 0.6)
               + 곡명/가수 prefix. "내게오는길" ↔ "내게 오는 길", 단어 순서 바뀐 검색도 매칭.
    2차 (오타용): 1차에 exact(곡명에 검색어 포함 or 가수가 검색어로 시작)가 하나도 없을 때만
               기존 띄어쓰기 trigram(%)으로 한 번 더 — 흔한 단어("of", "you")가 들어가면 2만 행 재검사라 느려서 평소엔 안 씀.
    정렬: 동일 곡 중복 제거 → exact 먼저 → 그 안에서 playlist_count(저장수) 순
    인덱스: idx_tracks_261128_nospace_trgm (sql/entity_search_nospace_index.sql), *_title_btree, *_artist_btree, *_title_trgm
    — 인덱스 표현식과 WHERE 표현식이 글자 그대로 같아야 탐. btree text_pattern_ops는 ILIKE 불가 → LIKE 유지."""
    rid = get_request_id()
    t0 = now_ms()
    q_ns = _nospace(query_text)
    if not q_ns:
        return []
    pool = await get_db_pool()
    limit = min(match_count * ENTITY_OVERFETCH, 200)
    rows = await pool.fetch(
        _ENTITY_SELECT + """
        WHERE replace(lower(title || artist), ' ', '') %> $2
           OR lower(title) LIKE lower($1) || '%'
           OR lower(artist) LIKE lower($1) || '%'
        """ + _ENTITY_ORDER,
        query_text, q_ns, limit,
    )
    rows = [dict(r) for r in rows]
    fallback = not any(r["exact"] for r in rows)
    if fallback:
        rows += [dict(r) for r in await pool.fetch(
            _ENTITY_SELECT + "WHERE lower(title || ' ' || artist) % lower($1)\n" + _ENTITY_ORDER,
            query_text, q_ns, limit,
        )]
    deduped = _dedupe_same_track(rows)
    deduped.sort(key=lambda r: (not r["exact"], -(r.get("playlist_count") or 0)))
    deduped = deduped[:match_count]
    logger.info(f"[{rid}] search_tracks_by_title total={elapsed_ms(t0):.1f}ms rows={len(rows)} "
                f"deduped={len(deduped)} fallback={fallback}")
    return deduped


ENTITY_OVERFETCH = 4  # 동일 곡 중복 제거 후에도 match_count를 채우기 위해 더 가져옴


def _nospace(text: str) -> str:
    """소문자 + 공백 전부 제거 (DB의 replace(lower(col), ' ', '')와 맞춤)"""
    return "".join((text or "").lower().split())


def _dedupe_same_track(rows: list[dict]) -> list[dict]:
    """곡명 + 가수가 모두 같은 곡(대소문자·띄어쓰기 무시)은 playlist_count가 가장 높은 1곡만 남김."""
    best: dict[tuple, dict] = {}
    for r in rows:
        key = (_nospace(r.get("title")), _nospace(r.get("artist")))
        if key not in best or (r.get("playlist_count") or 0) > (best[key].get("playlist_count") or 0):
            best[key] = r
    return list(best.values())

logger = logging.getLogger(__name__)

router = APIRouter()


class SmartSearchRequest(BaseModel):
    query: str
    entity_limit: Optional[int] = 20
    mood_top_k: Optional[int] = 40
    mood_candidates: Optional[int] = 100
    mmr_lambda: Optional[float] = 0.7
    user_id: Optional[str] = None


async def _mood_search(projected_embedding_np: np.ndarray, candidates: int, top_k: int, mmr_lambda: float):
    """CLIP projected_embedding 기반 무드 검색 + MMR"""
    pool = await get_db_pool()
    rows = await fetch_clip_ann(pool,
        f"""
        SELECT
            te.track_key::text,
            t.title::text,
            t.artist::text,
            t.album::text,
            t.release_year,
            t.playlist_count,
            t.cover_image_url::text,
            t.apple_music_id::text,
            te.projected_embedding::text
        FROM {TV_CLIP} te
        JOIN {T} t ON te.track_key = t.track_key
        ORDER BY te.projected_embedding::halfvec(512) <=> $1::halfvec(512)
        LIMIT $2
        """,
        str(projected_embedding_np.tolist()),
        candidates,
    )

    if not rows:
        return []

    candidate_ids = []
    candidate_embs = []
    candidate_data = {}

    for row in rows:
        emb_str = row["projected_embedding"]
        if emb_str:
            emb = np.array(json_module.loads(emb_str), dtype=np.float32)
            candidate_ids.append(row["track_key"])
            candidate_embs.append(emb)
            candidate_data[row["track_key"]] = {
                "track_key": row["track_key"],
                "track": row["title"],
                "track_name": row["title"],
                "artist": row["artist"],
                "album": row["album"],
                "release_year": row["release_year"],
                "playlist_count": row["playlist_count"],
                "cover_image_url": row["cover_image_url"],
                "apple_music_id": row["apple_music_id"],
            }

    selected_ids, selected_scores = mmr_rerank(
        projected_embedding_np,
        np.array(candidate_embs),
        candidate_ids,
        top_k=top_k,
        lambda_param=mmr_lambda,
    )

    results = []
    for track_key, score in zip(selected_ids, selected_scores):
        item = dict(candidate_data[track_key])
        item["similarity"] = score
        results.append(item)
    return results


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-8)


SUGGEST_CANDIDATES = 20   # 검색어 기준 상위 N개 caption 안에서만 취향으로 재정렬
SUGGEST_QUERY_WEIGHT = 0.8  # 재정렬 점수 = 0.8 × z(검색어) + 0.2 × z(취향)


async def _query_suggest_for_search(search_proj: np.ndarray, user_id: Optional[str], pool, query: str = "") -> list:
    """검색어 임베딩으로 caption 후보 → (로그인 시) 취향으로 재정렬 → query_mood_cache에서 top 3 쿼리+트랙 반환

    취향은 후보를 고르지 않고 순서만 바꾼다. 예전처럼 전체 caption에서 0.5:0.5로 섞으면
    '공부할 때', '새벽 감성' 같은 모호한 검색어(검색어 z 최대 3~4)에서 취향 1위 caption(z ~5.6)이
    검색어와 상관없이 끼어들었음 (예: 공부할 때 → 발라드, 검색어 기준 57위)."""
    try:
        from routes.query_suggest import _caption_norm, _caption_texts, medoid_caption_scores, pick_unique

        if _caption_norm is None:
            return []

        # caption 유사도: 검색어
        q_norm = search_proj / (np.linalg.norm(search_proj) + 1e-8)
        sims = _caption_norm @ q_norm  # (N,)
        order = np.argsort(-sims)

        # user medoid 있으면 검색어 상위 후보 안에서만 취향(softmax 집계) 반영해 재정렬
        if user_id:
            row = await pool.fetchrow(
                "SELECT medoids::text FROM user_interest_clusters WHERE user_id = $1",
                user_id,
            )
            if row and row["medoids"]:
                medoid_embs = np.array(json_module.loads(row["medoids"]), dtype=np.float32)
                med_sims = medoid_caption_scores(medoid_embs)
                # z-score는 전체 caption 기준 (두 점수 분포가 달라 그대로 섞으면 분산 큰 쪽이 좌우함)
                mixed = SUGGEST_QUERY_WEIGHT * _zscore(sims) + (1 - SUGGEST_QUERY_WEIGHT) * _zscore(med_sims)
                cand = order[:SUGGEST_CANDIDATES]
                order = cand[np.argsort(-mixed[cand])]

        # 검색어와 같은 키워드, 표기만 다른 같은 키워드('hip-hop'/'hip hop')는 제외하고 3개
        top_idx = pick_unique(order, 3, exclude=(query,))
        queries = [str(_caption_texts[i]) for i in top_idx]

        # query_mood_cache에서 트랙 조회
        cache_rows = await pool.fetch(
            "SELECT query, tracks FROM query_mood_cache WHERE query = ANY($1)",
            queries,
        )
        track_map = {r["query"]: json_module.loads(r["tracks"]) for r in cache_rows}

        return [{"query": q, "tracks": track_map.get(q, [])} for q in queries]
    except Exception as e:
        logger.warning(f"[smart-search] query_suggest_for_search error: {e}")
        return []


async def _get_embedding(query: str, pool) -> tuple[np.ndarray, bool]:
    """캐시된 임베딩 조회, 없으면 OpenAI 호출. (embedding_np, cache_hit) 반환"""
    row = await pool.fetchrow(
        "SELECT embedding::text FROM keyword_embeddings WHERE keyword = $1",
        query.lower()
    )
    if row and row["embedding"]:
        emb = np.array(json_module.loads(row["embedding"]), dtype=np.float32)
        return emb, True
    raw_emb = await get_openai_embedding_with_retry(query)
    return np.array(raw_emb, dtype=np.float32), False


@router.post("/smart-search")
async def smart_search(request: SmartSearchRequest):
    """의도 분류 → 엔티티/무드 결과 동시 반환"""
    request_id = get_request_id()
    start_ms = now_ms()

    if not request.query or not request.query.strip():
        raise HTTPException(status_code=400, detail="Missing query")

    query = request.query.strip()

    try:
        # 1. 임베딩 (캐시 → 없으면 OpenAI)
        t_emb = now_ms()
        pool = await get_db_pool()
        emb_np, cache_hit = await _get_embedding(query, pool)
        emb_ms = elapsed_ms(t_emb)
        logger.info(f"[{request_id}] /smart-search emb={'cache' if cache_hit else 'openai'}={emb_ms:.1f}ms query='{query}'")

        emb_tensor = torch.tensor(emb_np).unsqueeze(0).to(device)

        # 2. Intent 판정 + CLIP 프로젝션 (동시, CPU ~1ms each)
        with torch.no_grad():
            intent_logits = intent_classifier(emb_tensor)
            mood_prob = F.softmax(intent_logits, dim=1)[0, 1].item()
            is_mood = mood_prob >= INTENT_THRESHOLD

            projected = playlist_clip_model.caption_proj(emb_tensor)
            projected_np = projected.cpu().numpy()[0]

        logger.info(f"[{request_id}] /smart-search intent={'mood' if is_mood else 'non'} mood_prob={mood_prob:.3f}")

        # 3. 엔티티 + 무드 + 쿼리 추천 병렬
        entity_coro = search_tracks_by_title_raw(query, match_count=request.entity_limit)
        mood_coro = (
            _mood_search(projected_np, request.mood_candidates, request.mood_top_k, request.mmr_lambda)
            if is_mood
            else asyncio.sleep(0)
        )
        query_suggest_coro = _query_suggest_for_search(projected_np, request.user_id, pool, query)

        entity_rows, mood_result, query_suggestions = await asyncio.gather(
            entity_coro, mood_coro, query_suggest_coro
        )

        # 엔티티 포맷
        entity_results = [
            {
                "track_key": r["track_key"],
                "track": r["title"],
                "track_name": r["title"],
                "artist": r["artist"],
                "album": r["album"],
                "release_year": r.get("release_year"),
                "playlist_count": r["playlist_count"],
                "similarity": r.get("similarity", 0),
                "cover_image_url": r.get("cover_image_url"),
                "apple_music_id": r.get("apple_music_id"),
            }
            for r in entity_rows
        ]

        mood_results = mood_result if isinstance(mood_result, list) else []

        total_ms = elapsed_ms(start_ms)
        logger.info(
            f"[{request_id}] /smart-search done total={total_ms:.1f}ms "
            f"entity={len(entity_results)} mood={len(mood_results)} suggestions={len(query_suggestions)}"
        )

        return {
            "query": query,
            "is_mood": is_mood,
            "mood_prob": round(mood_prob, 3),
            "entity_results": entity_results,
            "mood_results": mood_results,
            "query_suggestions": query_suggestions,
        }

    except Exception as e:
        logger.error(f"[{request_id}] /smart-search error: {e}")
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
