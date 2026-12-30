# 백엔드 변경 이력

최신이 위. 커밋 해시는 `main` 기준.

---

## 2026-12-30

### 버그 수정 — `0d545de`
- **`/recent-searches`가 최신 검색어를 반환하지 않던 문제**: 검색어 알파벳순으로 `LIMIT limit*3`을 자른 뒤 그 안에서만 최신순 정렬 → 검색어 종류가 30개를 넘으면 최근 검색어가 빠짐. `MAX(created_at)` 기준 정렬로 수정.
- **구버전 `tracks`(8.2만 곡) 참조 제거**: `/recent-plays`, `/comments/my`가 `T`(`tracks_261128`)와 JOIN. 구 테이블에만 있는 track_key의 재생 기록·코멘트는 목록에서 빠짐.

### 구조 — `0d545de`
- `/recent-searches`, `/recent-plays`를 `routes/action_log.py`에서 **`routes/history.py`**로 분리. URL 동일. `action_log.py`는 `/log-action`만.
- `DELETE /recent-searches/{query}`는 `get_current_user`로 명시 (동작 동일: 토큰 없으면 401).

### 성능 — `a5abbaf`
- **OpenAI 임베딩 호출을 `AsyncOpenAI`로 전환**. 동기 클라이언트가 호출 동안(보통 1~2초, 장애 시 최대 ~40초) **이벤트 루프 전체를 막아** 다른 유저 요청까지 대기하던 문제.
  - `utils.get_openai_embedding_with_retry`가 `async` → 호출부(`smart_search`, `playlist_builder`×2, `main` 워밍업)에서 `await` 필수.
  - SDK 자체 재시도 `max_retries=0` — tenacity 3회와 중첩돼 최대 9회 시도하던 문제.
  - 주의: `openai==1.3.7`은 `httpx>=0.28`과 호환 안 됨 (`proxies` 인자). 서버는 `requirements.txt`에서 `httpx==0.27.0` 고정.

### 추천 검색어 — `fe4519d`
- **medoid 유사도 집계: 평균 → softmax(logsumexp), τ=0.05**. 평균은 여러 취향의 중간에 있는 무난한 caption을 올려 취향이 뭉개짐.
  - 예: 힙합/재즈 유저 → 평균은 "lo-fi chill"(0.5/0.5)이 1등, softmax는 "hip-hop" 1등.
  - 적용: `/query-suggest`(캐시 20개 생성 포함), `/smart-search`의 `query_suggestions`. 공통 헬퍼 `query_suggest.aggregate_medoid_sims` / `medoid_caption_scores`.
- **smart-search**: 검색어 점수와 취향 점수를 z-score 표준화 후 0.5:0.5 혼합 (softmax 점수의 분산이 커서 취향 쪽이 순위를 좌우하던 문제 방지).
- caption 정규화 행렬을 서버 시작 시 1회 계산 (`_caption_norm`).

### smart-search 추천 검색어 취향 비중 축소
- 전체 caption 0.5:0.5 혼합 → **검색어 상위 20개 안에서 0.8:0.2 재정렬**. 검색어 16개 비교에서 0.5:0.5는 9개 검색어에 '발라드'(취향 1위 caption)가 끼어듦 (공부할 때·힙합·드라이브 등). 재정렬 후 추천 3개는 모두 검색어 기준 8위 이내.
- 대표곡 수(그룹당 3개)는 유지.
- **같은 키워드 제외**: 검색어 자체('발라드' 검색 → '발라드' 추천)와 표기만 다른 중복('hip-hop'/'hip hop', 44그룹)을 추천에서 제외. `/query-suggest` 풀에도 적용 (`query_suggest.pick_unique`).

### 취향 클러스터 통일 — `d0fb049`
- **`clustering.py`** 신설: `cluster_favorites`, `pick_medoids`, `global_pooling`.
- `/favorites/clustered`, `recompute_clusters`(→ `user_interest_clusters`), `query_suggest._compute_medoids`가 같은 함수 사용.
  - 기존 추천용: 최근 50곡 · 정규화 없음 · 고정 임계값 α=2.0 → 찜 85곡 유저가 사이트 9그룹 vs 추천용 23클러스터(1곡짜리 12개, medoid 40개).
  - 통일 후: 찜 전체 · 정규화 · silhouette · 4곡 미만 재배정 · 그룹당 medoid 3개 → 9그룹, medoid 27개.
- 두 쿼리를 같은 집합(`T` JOIN)·같은 순서(`created_at DESC, track_key`)로 맞춰 화면 그룹 = 추천용 그룹 보장.
- 찜 **해제** 시에도 재계산. 찜 6곡 미만이 되면 `user_interest_clusters`·`user_query_suggestions` 행 삭제.
- DB 스키마 변경 없음. 배포 후 클러스터 보유 유저 3명 재계산 (k 23→9, 21→8, 2→2), 추천 검색어 캐시 초기화.

### 남은 이슈
- `/dynamic-next`: 후보 없이 호출 시 `ORDER BY <=> DESC`가 HNSW를 못 타서 풀스캔, 결과도 거의 고정.
- `/smart-search`, `/query-suggest`가 `user_id`를 요청 본문으로 받음 (JWT 미검증). 웹은 `user_id`를 안 보내 개인화 안 됨.
- `keyword_embeddings`에 쓰는 코드가 없어 새 검색어는 매번 OpenAI 호출. OpenAI 실패 시 엔티티 검색까지 실패.
- 플레이리스트 비로그인 저장이 게스트 UUID 하나를 공유.
- `docs/architecture.md`의 ML 모델 섹션 등은 운영과 다른 내용이 남아 있음 → 문서 재구성 때 정리.
- `caption_pipeline/build_query_mood_cache.py`(미커밋)에 DB 비밀번호 평문 — 커밋 금지. `precache_caption_embeddings.py`(미커밋)는 512d를 `keyword_embeddings`에 넣는 스크립트라 실행 금지.
