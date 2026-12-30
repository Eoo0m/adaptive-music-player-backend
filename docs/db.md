# DB

## 운영 테이블 (TABLE_SUFFIX)

트랙/벡터 테이블명은 `config.py`가 `.env`의 `TABLE_SUFFIX`를 붙여 만든다. **현재 운영: `261128`** (약 28만 곡).
코드에서는 `T` / `TV_SIMGCL` / `TV_CLIP` 상수만 사용 (테이블명 하드코딩 금지).

| 운영 테이블 | 설명 |
|---|---|
| `tracks_261128` | 트랙 메타 (track_key, title, artist, album, cover_image_url, apple_music_id, isrc, playlist_count, aliases text[], release_year smallint, genres text[], tags text[]) — 279,807행 |
| `track_vectors_simgcl_261128` | SimGCL embedding 64d. recommend, next/dynamic-next, music-map, interest-profile, favorites 클러스터링 |
| `track_vectors_clip_261128` | CLIP projected_embedding 512d. smart-search 무드, playlist-builder, interest-profile |

`tracks_261128` 채움률 (2026-12-04): apple_music_id / cover_image_url / isrc ~99%, release_year 35.5%, genres 24.9%, tags 17.9%, aliases 9.9%

## 테이블 목록

| 테이블 | 설명 |
|---|---|
| `tracks` | (구버전, 운영 미사용) 트랙 메타 약 8.2만 곡 |
| `track_embeddings` | (레거시, 운영 미사용) SimGCL 64d + CLIP 512d + Two-Tower 128d 통합 |
| `track_vectors_simgcl` | (구버전, 운영 미사용) SimGCL embedding 64d |
| `track_vectors_clip` | (구버전, 운영 미사용) CLIP projected_embedding 512d |
| `track_vectors_twotower` | Two-Tower itemtower_embedding 128d |
| `keyword_embeddings` | 자주 쓰이는 무드 키워드 임베딩 캐시 (OpenAI text-embedding-3-large **3072d 원본**). `/smart-search` 가속용. CLIP 모델과 무관 — 512d로 덮어쓰면 안 됨 |
| `search_keywords` | 자동완성용 키워드 + 검색수 |
| `users` | Apple OAuth 유저 |
| `user_favorites` | 찜 목록 |
| `user_action_logs` | 행동 로그 (search/play/favorite/select/recommend) |
| `user_interest_clusters` | 찜 취향 클러스터 (k, medoids 64d 그룹당 최대 3개, global_embedding 64d, track_keys). `clustering.py` 방식 — `/favorites/clustered`와 같은 그룹. 찜 추가/해제 시 갱신 |
| `user_maps` | 취향지도 DB 캐시 |
| `user_playlists` | 플리 빌더로 저장한 플레이리스트 (track_keys text[]) |
| `track_comments` | 트랙별 유저 코멘트 (user_id, track_key, text, created_at) — 2026-11-23 추가 |
| `query_mood_cache` | 쿼리 텍스트 → 트랙 목록 사전 계산 캐시 (query TEXT PK, tracks JSONB). 로컬 `build_query_mood_cache.py`로 2042개 쿼리 미리 계산 — 2026-11-26 추가 |
| `user_query_suggestions` | 유저별 추천 쿼리 20개 텍스트 저장 (user_id TEXT PK, suggestions JSONB). 찜 추가/해제로 클러스터 갱신 시 자동 업데이트 (medoid별 softmax 집계 τ=0.05) — 2026-11-26 추가 |
| `listening_logs` | 재생 로그 (미사용) |

---

## pgvector 연산자

**절대 혼동 금지.**

| 연산자 | 의미 | 필요 인덱스 opclass |
|---|---|---|
| `<=>` | Cosine distance | `vector_cosine_ops` |
| `<#>` | Negative Inner Product | `vector_ip_ops` |
| `<->` | L2 distance | `vector_l2_ops` |

현재 모든 벡터 인덱스는 cosine opclass(`vector_cosine_ops` / `halfvec_cosine_ops`) → **반드시 `<=>` 사용**.
`<#>`로 바꾸면 인덱스 못 타고 풀스캔 → 5~30초 소요.

similarity 공식: `(1 - (embedding <=> query))::float`

---

## 인덱스 (운영 261128)

```sql
-- 트랙 텍스트 검색 (2026-12-04 생성 — 261128 테이블 전환 때 누락돼 있었음)
CREATE INDEX CONCURRENTLY idx_tracks_261128_title_trgm
  ON tracks_261128 USING gin ((lower(title || ' ' || artist)) gin_trgm_ops);     -- 29MB
CREATE INDEX CONCURRENTLY idx_tracks_261128_title_btree
  ON tracks_261128 USING btree (lower(title) text_pattern_ops);                 -- 8.5MB
CREATE INDEX CONCURRENTLY idx_tracks_261128_artist_btree
  ON tracks_261128 USING btree (lower(artist) text_pattern_ops);                -- 3.6MB
-- 엔티티 검색 띄어쓰기 무시 (2026-12-30, sql/entity_search_nospace_index.sql, 생성 20초)
CREATE INDEX CONCURRENTLY idx_tracks_261128_nospace_trgm
  ON tracks_261128 USING gin ((replace(lower(title || artist), ' ', '')) gin_trgm_ops);  -- 33MB

-- SimGCL
CREATE INDEX idx_track_vectors_simgcl_261128_hnsw
  ON track_vectors_simgcl_261128 USING hnsw (embedding vector_cosine_ops)
  WITH (m = 16, ef_construction = 64);                                          -- 152MB

-- CLIP: HNSW 아님 (아래 "CLIP 인덱스" 참고)
CREATE INDEX idx_track_vectors_clip_261128_ivf
  ON track_vectors_clip_261128
  USING ivfflat ((projected_embedding::halfvec(512)) halfvec_cosine_ops) WITH (lists = 280);  -- 314MB, 빌드 36초
```

인덱스 확인:
```sql
SELECT tablename, indexname, indexdef FROM pg_indexes
WHERE tablename IN ('tracks_261128', 'track_vectors_simgcl_261128', 'track_vectors_clip_261128');
```

### 인덱스를 타는 쿼리 작성 규칙

- **텍스트 prefix 검색**: `text_pattern_ops` btree는 `ILIKE`를 지원하지 않음 → `lower(title) LIKE lower($1) || '%'`.
  `OR`로 묶인 조건 중 하나라도 인덱스를 못 타면 전체가 Seq Scan (28만 행 ~1.4s). 수정 후 ~20–300ms.
- **HNSW 반환 개수 상한**: HNSW는 `hnsw.ef_search`(기본 40)개까지만 반환. LIMIT > 40이면 트랜잭션 안에서
  `SET LOCAL hnsw.ef_search = N` 필수 — 안 하면 조용히 40개로 잘림.
- **CLIP 검색**: `ORDER BY projected_embedding::halfvec(512) <=> $1::halfvec(512)` (인덱스 표현식과 정확히 같아야 함),
  `database.fetch_clip_ann()`으로 실행 (트랜잭션 내 `SET LOCAL ivfflat.probes = CLIP_IVF_PROBES`).

---

## CLIP 인덱스: HNSW 대신 IVFFlat (2026-12-03)

**배경**: Supabase 컴퓨트가 Micro (RAM ~948MB, shared_buffers 256MB). 28만 × 512d HNSW 빌드가
그래프 크기 ~250MB를 넘는 순간(float32 ≈ 10.4만 행, halfvec ≈ 20.6만 행) 디스크 랜덤 IO로 바뀌어
분당 수백 행 → 수 시간 소요. 무거운 IO가 Disk IO 버스트 예산까지 소진시킴.

- `maintenance_work_mem`을 256MB로 올리면 오히려 swap 발생 → 더 느려짐 (기본 64MB 권장)
- 꺾이는 지점은 maintenance_work_mem이 아니라 **인덱스 크기 vs 캐시 가능한 메모리**로 결정됨
- 같은 이유로 **HNSW가 걸린 테이블에 대량 INSERT 금지** (오전에 4시간 걸린 원인) → 인덱스 DROP → INSERT → 재생성

**IVFFlat 측정 (캡션 쿼리 200개, 정확한 검색 대비)**

| probes | recall@10 | recall@80 | p50 |
|---|---|---|---|
| 5 | 0.874 | 0.833 | 56ms |
| **10 (운영)** | **0.921** | **0.899** | 247ms |
| 20 | 0.964 | 0.947 | 296ms |
| 40 | 0.988 | 0.978 | 506ms |

`CLIP_IVF_PROBES` 환경변수로 조정. 컴퓨트를 올리면 HNSW로 되돌릴 수 있음 (파이프라인 스크립트는 HNSW 유지 중).

---

## 테이블 분리 배경 (구버전 기록 — 테이블명은 당시 기준)

### 2026-10-30 DB 크래시

`track_embeddings` 한 테이블에 메타 + 벡터 3종이 함께 있어 행이 무거웠음(~3KB+).
배치 UPDATE 시 MVCC 특성상 어떤 컬럼을 바꿔도 새 행 버전을 통째로 쓰고,
HNSW 인덱스 3개가 전부 갱신 → 짧은 간격의 50개 배치 UPDATE로 DB 연결 포화 → 완전 크래시.

HOT update 비율: 6.59% (행이 커서 페이지당 여유 공간 없음 → HOT 불가).

### 현재 구조

`track_embeddings` (레거시) + 분리된 `track_vectors_*` 테이블 병존.
메타 조회는 `tracks`, 벡터 검색은 `track_vectors_simgcl` 사용.

```sql
-- 올바른 쿼리 패턴 (HNSW 인덱스 활용)
-- 1. 현재 트랙 임베딩 먼저 조회
SELECT embedding::text FROM track_vectors_simgcl WHERE track_key = $1;

-- 2. ANN 검색
SELECT t.*, (1 - (v.embedding <=> $2::vector))::float AS similarity
FROM track_vectors_simgcl v
JOIN tracks t ON v.track_key = t.track_key
WHERE v.track_key != $1
ORDER BY v.embedding <=> $2::vector
LIMIT $3;
```

> **주의**: WITH 절(CTE) 패턴은 HNSW 인덱스를 못 타는 경우 있음 → 2-step 쿼리 사용.

### track_vectors_clip 복사 (2026-11-21~22 완료)

`track_embeddings.projected_embedding` (512d, ~81,699행) → `track_vectors_clip` 복사.

**실패했던 방법들**:
- `INSERT INTO track_vectors_clip SELECT ... FROM track_embeddings` 단일 쿼리 → statement_timeout 초과 (512d × 81,699행 ≈ 167MB)
- asyncpg 배치 스크립트 (로컬/NCP) → PgBouncer 6543 포트가 풀 고갈 (ECHECKOUTTIMEOUT)
- NCP 서버에서 direct 연결 시도 → Supabase Direct connection이 IPv6 전용이라 NCP(IPv4)에서 불가

**해결 방법**:
1. Supabase IPv4 Add-on 활성화 ($4/월) → Direct connection(5432 포트) 가능하게 됨
2. NCP 서버에서 `DIRECT_URL=postgresql://postgres:...@db.yxihvsnrszafmluyjqke.supabase.co:5432/postgres` 로 연결
3. `SET statement_timeout = 0` 설정 후 200행씩 SELECT → executemany INSERT 배치 반복
4. `ON CONFLICT (track_key) DO NOTHING`으로 중단/재시작 시 중복 없이 이어서 가능

**스크립트**: `tmp/copy_clip_embeddings.py`

코드 전환도 완료 (2026-11-21):
- `smart_search.py`: `track_embeddings` → `track_vectors_clip`
- `interest_profile.py`: projected_embedding 조회 → `track_vectors_clip`
- `recommend.py`, `dynamic_streaming.py`, `music_map.py`, `playlist_builder.py`: `track_embeddings` → `track_vectors_simgcl`
