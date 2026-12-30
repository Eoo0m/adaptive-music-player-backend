-- 엔티티 검색 띄어쓰기 무시용 인덱스 (2026-12-30)
-- "내게오는길" ↔ "내게 오는 길 조이": 띄어쓰기 뺀 곡명+가수에 대한 trigram (%> word_similarity)
-- routes/smart_search.py search_tracks_by_title_raw 의 WHERE 표현식과 글자 그대로 같아야 인덱스를 탐.
-- CONCURRENTLY → 서비스 중단 없음 (트랜잭션 밖에서 실행)
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_tracks_261128_nospace_trgm
ON tracks_261128 USING gin ((replace(lower(title || artist), ' ', '')) gin_trgm_ops);
