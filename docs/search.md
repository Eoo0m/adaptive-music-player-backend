# 검색

## 자동완성 (`/search-autocomplete`)

### 테이블: `search_keywords`

```sql
CREATE TABLE search_keywords (
    keyword      TEXT PRIMARY KEY,
    search_count INT NOT NULL DEFAULT 0
);
CREATE INDEX idx_search_keywords_prefix ON search_keywords (keyword text_pattern_ops);
CREATE INDEX idx_search_keywords_trgm   ON search_keywords USING GIN (keyword gin_trgm_ops);
```

약 79,672개 키워드 (곡명 + 아티스트). 검색할 때마다 `/log-action`을 통해 `search_count` 자동 증가.

### 스코어링

```sql
score = prefix_bonus                              -- 1.0 (keyword LIKE q%)
      + trigram_similarity(keyword, q) * 0.4
      + ln(search_count + 1) * 0.3               -- 인기도
```

- 최대 8개 반환
- 응답: `{ "suggestions": ["Taylor Swift", ...] }`

---

## 스마트 검색 (`/smart-search`)

검색어 하나로 엔티티(곡명/아티스트) + 무드(분위기) 결과를 동시에 반환.
프론트(웹), iOS 앱 모두 이 엔드포인트만 사용.

### 처리 흐름

```
1. 임베딩 (keyword_embeddings 캐시 hit → miss 시 OpenAI API 호출)
2. Intent Classifier → mood 여부 판정 (~1ms, CPU)
3. CLIP 프로젝션 → 512d (~1ms, CPU)
4. asyncio.gather:
   ├─ 엔티티 검색: trigram 텍스트 쿼리 (항상 실행)
   └─ 무드 검색: projected_embedding ANN + MMR (is_mood일 때만)
5. 통합 반환
```

### 엔티티 검색 (`search_tracks_by_title_raw`) — 띄어쓰기 무시 (2026-12-30)

검색어·곡명 모두 **공백을 뺀 문자열**로 비교 (Elasticsearch의 "공백 제거 필드 + ngram"을 pg_trgm으로 구현). `q_ns` = 검색어 소문자 + 공백 제거.

```sql
-- 1차 (빠름, 항상)
WHERE replace(lower(title || artist), ' ', '') %> q_ns   -- GIN trigram (idx_tracks_261128_nospace_trgm), word_similarity ≥ 0.6
   OR lower(title)  LIKE lower($1) || '%'                 -- btree text_pattern_ops
   OR lower(artist) LIKE lower($1) || '%'                 -- btree text_pattern_ops
-- 2차 (오타용): 1차 결과에 exact가 하나도 없을 때만
WHERE lower(title || ' ' || artist) % lower($1)          -- 기존 GIN trigram (idx_tracks_261128_title_trgm)

exact = 곡명(공백 제거)에 q_ns 포함 OR 가수(공백 제거)가 q_ns로 시작
ORDER BY exact DESC, playlist_count DESC NULLS LAST, id
LIMIT min(entity_limit × 4, 200)
```

- **"내게오는길" ↔ "내게 오는 길"**: 기존 trigram은 공백 기준 단어별로 쪼개서("내게/오는/길") 붙여 쓴 검색어("내게오/게오는/오는길")와 겹치는 조각이 없었음. 공백을 빼고 쪼개면 양쪽이 같은 조각 → 유사도 1.0
- 단어 순서가 바뀐 검색("ed sheeran shape of you")도 1차에서 잡힘
- **기존 trigram(%)을 1차에서 뺀 이유**: "of", "you" 같은 흔한 조각 때문에 2만 행 재검사 → 영어 검색 ~300ms. 1차만이면 20–160ms. 대신 오타("shap of you")는 exact가 없을 때 2차로 처리 (~280ms)
- **정렬**: 중복 제거 후 exact(곡명 포함·가수 일치) 먼저 → 그 안에서 **저장수(playlist_count)** 순. 저장수만으로 정렬하면 유사도로만 걸린 인기곡이 정확히 일치하는 곡 위로 올라옴
- 남은 한계: 가수 한글/영문 표기가 다르면 못 찾음 ("뉴진스" ↔ NewJeans, "bts" ↔ 방탄소년단, "iu" ↔ 아이유) → `aliases` 컬럼(채움률 10%) 활용 필요
- **동일 곡 중복 제거**: 곡명 + 가수가 모두 같은 곡(대소문자·띄어쓰기 무시)은 `playlist_count`가 가장 높은 1곡만 남기고 `entity_limit`개 반환.
  가수가 다르면 같은 제목이어도 각각 노출. `"Spring Day - Live"`처럼 제목이 다르면 다른 곡으로 취급.
  - 예: "spring day" 상위 20개 서로 다른 곡 14 → 20 (방탄소년단 Spring Day 4개 → playlist_count 214 하나)
- **`ILIKE` 쓰지 말 것** — `text_pattern_ops` btree가 `ILIKE`를 못 타서 OR 전체가 Seq Scan이 됨
- 성능: 엔티티 검색 ~1,400ms → ~20–300ms, smart-search 전체 ~2s → ~0.2–0.8s (2026-12-04, 인덱스 생성 + 쿼리 수정)

### 키워드 임베딩 캐시 (`keyword_embeddings`)

```sql
CREATE TABLE keyword_embeddings (
    keyword   TEXT PRIMARY KEY,
    embedding vector(3072) NOT NULL  -- text-embedding-3-large
);
```

약 1,000개 자주 쓰이는 무드 키워드 사전 저장 (rock, chill, lofi, workout, 80s, …).
캐시 hit 시 OpenAI API 호출 없이 즉시 프로젝션 단계로 이동 → ~300ms 절약.
캐시 miss인 신규 키워드는 OpenAI를 호출하되 자동 저장하지 않음 (수동 관리).

```python
# _get_embedding 로직
row = await pool.fetchrow(
    "SELECT embedding::text FROM keyword_embeddings WHERE keyword = $1",
    query.lower()
)
if row:
    return np.array(json.loads(row["embedding"])), True  # cache hit
return np.array(get_openai_embedding_with_retry(query)), False
```

### 무드 검색

1. `projected_embedding` ANN: `ORDER BY projected_embedding::halfvec(512) <=> $query::halfvec(512) LIMIT candidates`
   — halfvec IVFFlat 인덱스, `fetch_clip_ann()`으로 `ivfflat.probes` 설정 후 실행 (`docs/db.md` "CLIP 인덱스" 참고)
2. MMR reranking: `lambda=0.7` (유사도 70% + 다양성 30%)
3. `top_k`개 반환

### 응답

```json
{
  "query": "lofi beats",
  "is_mood": true,
  "mood_prob": 0.923,
  "entity_results": [...],
  "mood_results": [...],
  "query_suggestions": [
    {"query": "chill vibes", "tracks": [...]},
    {"query": "late night jazz", "tracks": [...]},
    {"query": "study beats", "tracks": [...]}
  ]
}
```

### 검색 후 쿼리 추천 (`query_suggestions`)

검색어 임베딩(512d)과 user medoid 임베딩을 하이브리드 스코어로 caption 유사도 계산 → `query_mood_cache`에서 top 3 쿼리+트랙 반환. 별도 API 호출 없이 `smart-search`와 병렬 실행되므로 추가 지연 없음.

- `user_id` 없으면 검색어 임베딩만으로 계산
- `user_id` 있으면 **검색어 기준 상위 20개 caption 안에서만** `0.8 × z(검색어) + 0.2 × z(취향)`으로 재정렬 (2026-12-30)
  - 취향은 후보를 고르지 않고 순서만 바꿈. 처음 적용했던 전체 0.5:0.5는 모호한 검색어(검색어 z 최대 3~4)에서 취향 1위 caption(z ~5.6)이 끼어듦 — 예: 공부할 때 → 발라드(검색어 기준 57위), 16개 검색어 중 9개에 '발라드'
  - z-score는 전체 caption 기준으로 계산
- **같은 키워드 제외** (2026-12-30): 검색어와 같은 caption, 표기만 다른 같은 caption('hip-hop'/'hip hop', 'Hindi pop'/'hindi pop' — 1733개 중 44그룹)은 건너뜀. 비교는 `query_suggest.normalize_caption`(대소문자·공백·하이픈 등 무시). 언어만 다른 같은 뜻('힙합'↔'hip-hop')은 못 거름. `/query-suggest`의 상위 40개 풀에도 같은 중복 제거 적용
  - 취향 점수 = medoid별 caption 유사도의 **softmax 집계** (`query_suggest.aggregate_medoid_sims`, τ=0.05)
  - 평균으로 합치면 여러 취향의 중간에 있는 무난한 caption이 올라와 취향이 뭉개짐 → softmax는 '어느 한 취향에라도 잘 맞는' caption을 올림 (항상 mean ≤ 점수 ≤ max)
  - 표준화: softmax 점수는 분산이 커서 그대로 섞으면 취향 쪽이 순위를 좌우함
- 검색어 임베딩은 `keyword_embeddings` 캐시 → 없으면 OpenAI (`AsyncOpenAI`, 2026-12-30부터 이벤트 루프를 막지 않음)
- `query_mood_cache`에 없는 쿼리는 빈 tracks 반환

**요청 파라미터 추가**: `user_id: Optional[str]`

---

## `/search-by-keyword` (구버전, 미사용)

무드 검색만 수행, 의도 분류 없음. 현재 프론트/앱 어디서도 호출하지 않음. `smart-search` 도입으로 대체됨.

---

## 자동완성 debounce

| 클라이언트 | debounce |
|---|---|
| iOS (SearchView) | 150ms |
| 웹 (search.js) | 150ms |

---

## iOS 자동완성 흐름

```
타이핑 (onChange) → 0.15s debounce
    → GET /search-autocomplete?q=...
        → 드롭다운 표시 (최대 8개)
            → 탭 → doSearch() 실행
                → POST /log-action (search)  ← search_count +1
```

---

## 액션 로그 (`/log-action`)

### action_type 목록

| action_type | 발생 시점 | search_query | selected_track_key | extra |
|---|---|---|---|---|
| `search` | 검색 실행 | 검색어 | - | - |
| `delete_recent_search` | 최근 검색어 삭제 | 삭제한 검색어 | - | - |
| `select_from_search` | 검색결과에서 트랙 탭 | - | 클릭한 트랙 | - |
| `select_from_recommend` | 추천/유사곡에서 트랙 탭 | - | 클릭한 트랙 | - |
| `favorite_add` | 찜 추가 | - | 찜한 트랙 | - |
| `favorite_remove` | 찜 삭제 | - | 찜 취소한 트랙 | - |
| `play` | 재생 시작 | - | 재생한 트랙 | - |
| `pause` | 일시정지 | - | 현재 트랙 | - |
| `next_similar` | 다음 유사곡 버튼 | - | 현재 트랙(from) | - |
| `next_dynamic` | 다이나믹 버튼 | - | 현재 트랙(from) | - |

`search_count` 증가는 `search` 타입만 해당.
