"""
유저 기록 조회 (/recent-searches, /recent-plays)

user_action_logs에 쌓인 로그 중 search / play 기록을 조회한다.
로그 저장(/log-action)은 routes/action_log.py.
"""

import logging
from fastapi import APIRouter, HTTPException, Request, Depends

from database import get_db_pool
from config import T
from routes.auth import get_current_user, get_optional_user

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/recent-searches")
async def recent_searches(limit: int = 10, user: dict | None = Depends(get_optional_user)):
    """최근 검색 키워드 목록 (유저 기반, 중복 제거, 최신순)"""
    if not user:
        return {"queries": []}
    try:
        pool = await get_db_pool()
        rows = await pool.fetch(
            """
            SELECT search_query, MAX(created_at) AS last_searched
            FROM user_action_logs
            WHERE action_type = 'search'
              AND user_id = $1::uuid
              AND search_query IS NOT NULL
              AND search_query != ''
            GROUP BY search_query
            ORDER BY last_searched DESC
            LIMIT $2
            """,
            user["user_id"], limit
        )
        return {"queries": [r["search_query"] for r in rows]}
    except Exception as e:
        logger.error(f"Recent searches error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to fetch recent searches")


@router.delete("/recent-searches/{query}")
async def delete_recent_search(query: str, user: dict = Depends(get_current_user)):
    """특정 검색 키워드 기록 삭제"""
    try:
        pool = await get_db_pool()
        await pool.execute(
            """
            DELETE FROM user_action_logs
            WHERE action_type = 'search'
              AND user_id = $1::uuid
              AND search_query = $2
            """,
            user["user_id"], query
        )
        return {"success": True}
    except Exception as e:
        logger.error(f"Delete recent search error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to delete search")


@router.get("/recent-plays")
async def recent_plays(req: Request, limit: int = 20, user: dict | None = Depends(get_optional_user)):
    """최근 재생 트랙 목록 (유저 기반, 중복 제거). 비로그인이면 X-Session-ID 헤더 기준"""
    if user:
        owner_col, owner_val = "l.user_id", user["user_id"]
        owner_cast = "::uuid"
    else:
        session_id = req.headers.get("X-Session-ID")
        if not session_id:
            return {"tracks": []}
        owner_col, owner_val, owner_cast = "l.session_id", session_id, ""

    try:
        pool = await get_db_pool()
        rows = await pool.fetch(
            f"""
            SELECT track_key, created_at, title, artist, cover_image_url, apple_music_id
            FROM (
                SELECT DISTINCT ON (l.selected_track_key)
                    l.selected_track_key AS track_key,
                    l.created_at,
                    t.title::text, t.artist::text, t.cover_image_url::text, t.apple_music_id::text
                FROM user_action_logs l
                JOIN {T} t ON t.track_key = l.selected_track_key
                WHERE l.action_type = 'play'
                  AND {owner_col} = $1{owner_cast}
                  AND l.selected_track_key IS NOT NULL
                ORDER BY l.selected_track_key, l.created_at DESC
            ) sub
            ORDER BY created_at DESC
            LIMIT $2
            """,
            owner_val, limit
        )

        tracks = [
            {
                "track_key": r["track_key"],
                "title": r["title"],
                "artist": r["artist"],
                "cover_image_url": r["cover_image_url"],
                "apple_music_id": r["apple_music_id"],
                "played_at": r["created_at"].isoformat(),
            }
            for r in rows
        ]
        return {"tracks": tracks}

    except Exception as e:
        logger.error(f"Recent plays error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to fetch recent plays")
