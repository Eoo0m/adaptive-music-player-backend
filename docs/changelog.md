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

### 엔티티 검색 띄어쓰기 무시 + 저장수 정렬
- 문제: "내게 오는 길"은 나오는데 "내게오는길"은 결과 0개 (기존 trigram이 공백 기준 단어별로 쪼개서 붙여 쓴 검색어와 겹치는 조각이 없음)
- 인덱스 1개 추가: `idx_tracks_261128_nospace_trgm` = 공백 뺀 `title || artist`에 GIN trigram (33MB, CONCURRENTLY 20초). 테이블 변경 없음
- 1차: 공백 뺀 문자열끼리 `%>`(word_similarity) + 곡명/가수 prefix. 2차: exact 결과가 없을 때만 기존 trigram(오타용)
- 정렬: 중복 제거(띄어쓰기 무시) → exact(곡명 포함·가수 일치) 먼저 → 저장수(playlist_count) 순
- 속도: 영어 검색 300–560ms → 20–160ms (기존 trigram이 "of"/"you" 같은 흔한 조각으로 2만 행 재검사하던 것을 1차에서 뺌). 오타 검색은 ~280ms
- 아이유·성시경 같은 가수 검색: 본인 곡이 feat 곡보다 위 (가수 일치도 exact)
- 서버 시작 워밍업이 `ILIKE`(인덱스 못 탐, 풀스캔)를 쓰던 것을 실제 검색 함수 호출로 교체
- 남은 한계: 가수 한글/영문 표기 차이("뉴진스" ↔ NewJeans, "bts" ↔ 방탄소년단) → `aliases` 활용 필요

### 남은 이슈
- `/dynamic-next`: 후보 없이 호출 시 `ORDER BY <=> DESC`가 HNSW를 못 타서 풀스캔, 결과도 거의 고정.
- `/smart-search`, `/query-suggest`가 `user_id`를 요청 본문으로 받음 (JWT 미검증). 웹은 `user_id`를 안 보내 개인화 안 됨.
- `keyword_embeddings`에 쓰는 코드가 없어 새 검색어는 매번 OpenAI 호출. OpenAI 실패 시 엔티티 검색까지 실패.
- 플레이리스트 비로그인 저장이 게스트 UUID 하나를 공유.
- `docs/architecture.md`의 ML 모델 섹션 등은 운영과 다른 내용이 남아 있음 → 문서 재구성 때 정리.
- `caption_pipeline/build_query_mood_cache.py`(미커밋)에 DB 비밀번호 평문 — 커밋 금지. `precache_caption_embeddings.py`(미커밋)는 512d를 `keyword_embeddings`에 넣는 스크립트라 실행 금지.

#### 추천 키워드: 한국어 검색어가 CLIP 투영에서 틀어짐 (예: 가을 → race day)
- 증상: '가을' 검색 시 추천 키워드에 'race day'가 뜸 (로그인·비로그인 모두 — 취향 무관, 검색어 기준 2위).
- 원인: 검색어 ↔ caption **텍스트끼리** 비교인데 둘 다 CLIP `caption_proj`(텍스트→곡 매핑용)로 투영한 뒤 비교함. 짧은 한국어 단어가 학습 분포 밖이라 엉뚱한 위치로 감.

  | 비교 | OpenAI 원본 3072d | CLIP 투영 후 |
  |---|---|---|
  | 가을 ↔ autumn vibes | 0.529 | 0.411 |
  | 가을 ↔ race day | **0.178** | **0.345** |
  | 가을 ↔ autumn chill | 0.508 | 0.291 |
  | autumn ↔ race day | 0.210 | 0.207 (영어 'autumn' 검색 시 race day 41위, 'fall'은 305위) |

- 해결안 — **섞는 방식으로 진행 예정: 원본으로 거르고, CLIP으로 순위**

  | 단계 | 공간 | 역할 |
  |---|---|---|
  | 1. 후보 거르기 | OpenAI 원본 3072d | 검색어와 뜻이 통하는 caption만 남김 (원본 유사도 기준값 미만 제외, 또는 원본 상위 N개). '가을 ↔ race day'(0.178) 같은 투영 왜곡 제거 |
  | 2. 같은 뜻 제외 | OpenAI 원본 3072d | 원본 유사도가 아주 높은 caption은 검색어와 같은 키워드로 보고 제외 ('힙합' ↔ 'hip-hop' 등 언어만 다른 중복). 지금의 표기 정규화(`normalize_caption`)와 병행 |
  | 3. 순위 | CLIP 512d | 남은 후보를 검색어 CLIP 유사도로 정렬 → 상위 20개 안에서 0.8:0.2 취향 재정렬 (현재 로직 그대로) |

  - 왜 섞나: CLIP 공간은 **같은 종류의 곡에 연결되는 caption끼리** 가까워서, 추천 키워드를 눌렀을 때 나오는 곡이 무드 검색 결과(역시 CLIP 공간)와 어울림 — 순위는 CLIP이 맞음. 반면 학습 분포 밖 입력(짧은 한국어)에 약하고 뜻이 정확히 맞는 caption을 오히려 내림('가을 ↔ autumn chill' 0.508 → 0.291) — 거르기는 원본이 맞음.
  - 메모리·속도는 판단 근거가 아님: caption 원본 1733×3072 ≈ 21MB (서버 여유 ~280MB), 계산은 둘 다 1ms 미만.
  - caption CLIP 512d(`caption_embs.npy`)는 그대로 필요: 취향 점수(medoid ↔ caption)와 `query_mood_cache`(caption ↔ 곡)는 CLIP 공간이 필수. 원본은 **추가로** 둠.
  - 구현 메모
    - caption 원본 임베딩 생성: `caption_pipeline/build_caption_embs_local.py`가 이미 OpenAI 원본(raw_np)을 만든 뒤 `caption_proj`를 적용함 → 원본도 `caption_embs_raw.npy`로 저장하도록 수정 (OpenAI 호출 1회, 몇 센트). 서버 시작 시 `set_caption_state`에서 같이 로드·정규화.
    - 검색어 원본 3072d는 smart-search에서 이미 있음 (`_get_embedding` 결과 `emb_np`) → `_query_suggest_for_search`에 넘기기만 하면 됨.
    - 기준값(1단계 하한, 2단계 상한)은 감으로 정하지 말고 데이터로: 참고값 — 가을 ↔ autumn vibes 0.529, 가을 ↔ autumn 0.679, 가을 ↔ race day 0.178.
  - **적용 전 16개 검색어로 지금 / 원본만 / 섞은 방식 비교표 확인할 것** (분석 스크립트: 실제 CLIP 모델은 서버 `clip_best.pt`를 로컬로 복사해 사용 — 서버에서 별도 프로세스로 모델을 띄우면 메모리 부족 위험).

#### caption 정제 규칙: caption은 고유명사를 살릴 것 (태그만 고유명사 제거)
- 'race day'는 원본 caption **'f1 vibes'**를 `caption_pipeline/refine_captions.py`(LLM 정제)가 바꾼 것. 규칙 "브랜드/고유명사 → 무드·장르·연대·계절·시간"을 따르다 무드도 장르도 아닌 상황 표현이 됨.
- 그 결과 연결 곡 9개(`query_mood_cache`)가 뒤죽박죽: Free Bird, She's A Rainbow, Lavender Haze (Remix), Now Or Never(Kendrick Lamar), M83, Simple Minds, Trace Adkins, G Flip, BLACKPINK.
- **방침**: 태그는 고유명사를 없애더라도, **caption은 고유명사를 살려도 됨** ('f1 vibes' → 'F1 soundtrack' 유지, 아티스트명·작품명 caption도 그대로). 사용자가 보는 추천 키워드라 구체적인 이름이 더 알아보기 쉬움.
  - 다음에 caption을 다시 정제할 때 `refine_captions.py`의 규칙 1(고유명사 변환)을 caption에는 적용하지 말 것. 태그 정제(`ml_pipeline/pipeline_v2/5_tags`)는 기존대로.
- 같이 할 것: caption마다 연결 곡 9개의 평균 SimGCL 유사도(곡 일관성)를 계산해 하위 caption을 점검하고, 빼거나 이름을 고칠 후보 정하기. 'race day'는 우선 제외 후보. caption 삭제는 `caption_texts.npy`/`caption_embs.npy`에서 지우면 되고 재학습 불필요.

#### 무드 검색: 태그 하이브리드 서치 (계획)
- 문제: "가을" 같은 짧은·모호한 검색어는 CLIP 임베딩 검색 하나로는 부족함 (위 투영 왜곡과 같은 원인).
- 재료는 이미 있음 (DB에는 아직 없음)
  - 곡별 태그: `ml_pipeline/pipeline_v2/5_tags/aggregate.py`의 lift 기반 태그 → `output/track_tags.parquet` (track_id, category, tag, score, count, n). `6_deploy/upload.py`가 `tags=None`으로 올려서 **DB 미반영**. 현재 `tracks_261128.tags`(17%)는 크롤러 `genres_to_tags`의 아티스트 장르 기반이라 별개이며 백엔드 미사용.
  - 태그 어휘 733개 / 카테고리 12개 (장르·연대·vibe·mood·에너지·활동·테마·날씨/계절·시간대·장소 등). 예: autumn 2742곡 / fall 1084 / 가을 701, rainy day 2106, 새벽 648, driving 1713, study 6528.
  - 태그 임베딩 `tag_embs.npy` (622×3072, **OpenAI 원본**) + `tag_emb_texts.json` → 검색어 원본 3072d와 바로 비교 가능 (가을 ↔ autumn 0.68). CLIP 투영 왜곡을 처음부터 피함.
- 흐름 (무드 검색일 때만, 엔티티 검색엔 미적용)
  1. **태그 고르기 (분해)**: 검색어 원본 3072d ↔ 태그 임베딩 → 카테고리별 최고 유사 태그(기준값 이상)만. 예: "비 오는 날 새벽 드라이브" → 날씨 rainy day / 시간대 late night / 활동 night drive
  2. **태그 곡 조회**: 곡 점수 = Σ(태그 score × 태그-검색어 유사도) → 여러 태그를 동시에 가진 곡이 위로
  3. **합치기**: 지금의 CLIP 무드 후보 100곡과 합집합 (태그 없는 곡도 놓치지 않게)
  4. **재정렬**: 관련도(태그 점수 + CLIP 유사도, z-score) 상위 후보 안에서만 취향(medoid 유사도)을 작은 비중(~0.2)으로 → MMR
- 주의
  - 취향 비중은 작게, **관련도로 후보를 먼저 정한 뒤 그 안에서만** (추천 키워드 0.5:0.5에서 취향이 검색어를 덮었던 교훈)
  - 태그는 태그 있는 플레이리스트에 들어간 곡만 → 인기곡 편향. 3번의 CLIP 합집합이 필요한 이유. 전체 28만 곡 중 태그 커버리지는 아직 미확인 (parquet 읽으려면 pyarrow)
  - 태그 정리 필요: 대소문자 중복(Late Night/late night, Party/party), 곡 0개 태그('외출 준비'), 다른 언어('dễ ngủ'). 업로드 시 합치기
- 진행 순서
  | 단계 | 내용 | 운영 영향 |
  |---|---|---|
  | 1. 오프라인 프로토타입 | parquet + tag_embs를 로컬에서 읽어 16개 검색어로 **지금 무드 결과 vs 하이브리드 곡 목록** 비교. track_id ↔ track_key 매핑 확인 | 없음 |
  | 2. DB 업로드 | `track_tags_261128`(track_key, category, tag, score) + `(tag)` 인덱스. 태그 중복 합침. 태그 임베딩은 파일로 서버에 둠 (622×3072 ≈ 7.6MB) | 새 테이블만 추가 |
  | 3. smart-search 연동 | 무드 경로에 1~4 추가, 지연 시간 측정 (태그 조회는 `tag = ANY($1)` 인덱스 조회 1회) | 배포 |
- **태그 붙이기 원칙: 맞는 태그가 없으면 억지로 분해하지 않음** (엔티티 링킹의 NIL 예측과 같은 문제)
  - 태그는 **필터가 아니라 가산점**: CLIP 후보는 항상 유지하고 태그 곡은 합집합·점수 혼합(RRF 또는 z-score)으로만 더함 → 태그가 잘못 붙어도 곡이 빠지지 않음
  - 붙일지 판단은 세 겹으로
    1. 카테고리별 기준값 (점수 분포가 카테고리마다 달라서 하나로 고정하면 깨짐)
    2. 1등 태그와 같은 카테고리 2등 태그의 점수 차이(margin)가 작으면 버림 (autumn/fall/가을 같은 동의어는 태그 정리 때 하나로 합쳐 둠)
    3. 결과로 확인 (Instacart 방식): 태그 곡들이 CLIP 후보와 거의 안 겹치거나, 검색어와의 CLIP 유사도가 낮으면 그 태그를 버림
  - 기준값은 라벨 데이터로 정함: 검색어 50~100개에 "맞는 태그 / 없음" 표시. **태그가 없어야 하는 검색어를 꼭 포함** ('f1', '아이유 느낌', '엄마 생일'). 평가할 때는 잘못 붙인 경우를 놓친 경우보다 크게 감점 (놓쳐도 CLIP 결과는 남으니까)
- **쿼리 태깅 구조: LLM은 선생, 실시간은 싼 방법** (LLM을 매 요청마다 부르면 느리고 비쌈)
  ```
  검색어 → ① 캐시에 LLM 태그가 있나? → 있으면 그대로 사용 (대부분의 요청)
          ② 없으면: 사전 매칭 + 임베딩 기준값으로 즉시 처리 (보수적으로, 애매하면 붙이지 않음)
                    + BackgroundTasks로 LLM 태깅 → 캐시에 저장 (다음 요청부터 정확)
  ```
  - LLM 태깅: 태그 목록 안에서만 고르게 하고 **"없음"을 선택지로 줌**. 복합 검색어 분해("겨울 감성인데 신나는 거")를 잘함
  - 처음 채울 캐시: `search_keywords` 검색어 + caption 1,733개를 LLM으로 한 번에 태깅 (작은 모델이면 몇 센트~1달러)
  - 사전 매칭: 태그 + 동의어 사전 (가을/autumn/fall → autumn), 한국어는 조사 제거 필요. 1ms 미만이지만 사전에 없는 표현("선선한 날")은 놓침 → 임베딩 기준값으로 보완
  - 나중에: 캐시가 수천 개 쌓이면 그걸 정답으로 **작은 multi-label 분류기**(검색어 3072d → 태그, `IntentClassifier`와 같은 구조, ~1ms)를 학습해서 ②를 대체 (distillation)
  - 행동 로그(검색 후 재생·찜한 곡의 태그)도 약한 라벨로 쓸 수 있음 — 검색량이 쌓이면
  - 참고 사례: Deezer Text2Playlist (LLM으로 명시·암시 태그 추출 → 카탈로그 태그 매칭 → 취향 재정렬, arXiv 2501.05894), Spotify (LLM 라우터가 장르·시기 필터 추가), Instacart (예측 카테고리와 검색어 임베딩 유사도가 낮으면 버림), LinkedIn (맞춤법 → query tagging → 의도 → 확장), NIL 예측 (arXiv 2305.15725)
- 1단계 프로토타입에서 같이 검증: 라벨 검색어 세트로 기준값 정하기, 사전 매칭 + 임베딩 기준값 결과와 LLM 태깅 몇 개를 나란히 비교
