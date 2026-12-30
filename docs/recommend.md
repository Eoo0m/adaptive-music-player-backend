# 추천

## `/next-track` — 유사곡

현재 곡과 **가까운** 트랙을 반환. 취향지도 내 트랙 중 상위 10%에서 랜덤 4개 선택.

```sql
-- 1. 현재 트랙 임베딩 조회
SELECT embedding::text FROM track_vectors_simgcl WHERE track_key = $1;

-- 2. 가까운 순 ANN
SELECT t.*, (1 - (v.embedding <=> $2::vector))::float AS similarity
FROM track_vectors_simgcl v
JOIN tracks t ON v.track_key = t.track_key
WHERE v.track_key != $1 AND v.track_key = ANY($3)  -- candidate_track_keys 필터
ORDER BY v.embedding <=> $2::vector
LIMIT top_k  -- 전체 후보의 10%
```

결과 중 랜덤 4개 반환.

---

## `/dynamic-next` — 다른 곡

현재 곡과 **먼** 트랙을 반환. 취향지도 내 트랙 중 상위 30%에서 랜덤 4개 선택.

```sql
-- 가장 먼 순 ANN (DESC)
ORDER BY v.embedding <=> $2::vector DESC
LIMIT top_k  -- 전체 후보의 30%
```

---

## pgvector ANN 최적화

기존: Python numpy로 300개 임베딩 코사인 유사도 계산 → ~1초
현재: pgvector HNSW 인덱스 `ORDER BY embedding <=> $vector`

인덱스: `idx_track_vectors_simgcl_261128_hnsw` (`vector_cosine_ops`, m=16, ef_construction=64)

> **주의**: HNSW는 `hnsw.ef_search`(기본 40)개까지만 반환. 40개 넘게 필요하면 트랜잭션 안에서
> `SET LOCAL hnsw.ef_search = N`. `/next-track`·`/dynamic-next`는 아직 이 설정이 없어
> `top_k`가 40을 넘으면 결과가 40개 안쪽으로 잘릴 수 있음 (미확인).

---

## `/recommend` — Dual Attention 추천

**Auth 선택 (JWT 있으면 취향 반영)**. 클릭한 곡(seed)을 기준으로 유저 취향 클러스터와의 Dual Attention 스코어로 랭킹.
웹 트랙 상세 "유사한 곡"은 `num_recommendations: 56`으로 호출.

### 입력
```json
{ "track_key": "...", "num_recommendations": 5, "exclude_track_keys": [] }
```

### 알고리즘

1. **ANN 후보 `max(200, 요청수×2)`개 (최대 400)** — seed 기준 SimGCL 64d cosine ANN.
   트랜잭션 안에서 `SET LOCAL hnsw.ef_search = 후보 수`.
   (2026-12-03 이전엔 이 설정이 없어 ef_search 기본값 40에 막혀 후보가 ~40개뿐이었고, 56곡 요청해도 다 못 채움)
2. **Interest Profile 조회** — `user_interest_clusters` 에서 k개 medoid + global_embedding (없으면 ANN 순서 그대로 반환)
3. **Dual Attention 계산** (τ = 0.2):
   - `SIA = softmax(cos(seed, medoids) / τ)` — seed의 클러스터 관심 분포
   - `CIA = softmax(cos(candidate, medoids) / τ)` — 후보의 클러스터 관심 분포
   - `Combined = normalize(SIA × CIA)` — 두 분포가 겹치는 클러스터 강조
   - `DA Score = Σ_j (Combined_j × cos(candidate, medoid_j))`
4. **Global Pooling Score** — `cos(candidate, global_embedding)` (유저 전체 취향 방향과의 유사도)
5. **Final Score = 0.8 × DA Score + 0.2 × Global Score**
6. Final Score 내림차순 정렬 → `num_recommendations`개 반환

> 클러스터별 가중치(중요도) 반영은 추후 예정.

저장곡 ≤ 5개 (클러스터 미생성) 또는 비로그인 → `mode: "ann_fallback"` 으로 ANN 유사도 순 반환.

**성능 (운영, 2026-12-03, 56곡 요청 50회)**: 성공 50/50, 56곡 채움 50/50.
처음 조회 p50 0.93s / p90 1.86s, 재조회 p50 0.37s (서버 ANN p50 0.40s / p90 1.16s).
첫 조회가 느리면 `CANDIDATE_LIMIT`를 200 → 120 정도로 줄여도 56곡은 채워짐.

### 응답
```json
{
  "recommendations": [...],
  "mode": "dual_attention",   // or "ann_fallback"
  "k": 3                      // 사용된 클러스터 수
}
```

---

## 취향 클러스터 (`user_interest_clusters`) — 2026-12-30 통일

찜 클러스터링은 **`clustering.py` 한 가지 방식**을 모든 기능이 공유한다.

| 쓰는 곳 | 언제 계산 |
|---|---|
| `/favorites/clustered` (사이트·앱 찜탭 "취향 그룹") | 요청 시 계산 (찜 85곡 기준 수십 ms) |
| `recompute_clusters` → `user_interest_clusters` 저장 | 찜 추가/해제 시 백그라운드 1회 |
| `/recommend`, `/query-suggest`, `/smart-search` | 저장된 medoid를 읽기만 함 (요청마다 클러스터링 안 함) |
| `query_suggest._compute_medoids` | 저장값이 없을 때 대체 경로 |

같은 찜 목록을 같은 순서(`created_at DESC, track_key`)로 넣으므로 Ward 결과가 같다
→ **화면에 보이는 취향 그룹 = 추천에 쓰는 그룹**.

### 알고리즘 (`clustering.cluster_favorites`)
1. 찜 **전체**의 SimGCL 64d 임베딩 L2 정규화 (norm이 1~8로 제각각이라 정규화 필수)
2. 8곡 미만이면 그룹 1개
3. Ward linkage → k ∈ [2, 10]을 silhouette(cosine)로 선택
4. 4곡 미만 그룹의 곡은 **곡 단위로** 가장 가까운 큰 그룹 centroid에 재배정
5. 대표곡(`pick_medoids`): 그룹마다 centroid에 가까운 곡 최대 3개 — 저장은 **원본(정규화 전) 64d** (`playlist_proj`가 원본 스케일로 학습됨)
6. Global Pooling: L2 정규화 평균 → 다시 정규화

찜 6곡 미만이 되면 `user_interest_clusters`·`user_query_suggestions` 행을 삭제 → `/recommend`는 ANN fallback.

### DB 테이블: `user_interest_clusters`

| 컬럼 | 타입 | 설명 |
|---|---|---|
| `user_id` | UUID PK | 유저 |
| `k` | INT | 그룹 수 |
| `medoids` | JSONB | `[[64d], ...]` 그룹당 최대 3개 대표곡 벡터 (큰 그룹부터) |
| `track_keys` | JSONB | medoid에 해당하는 track_key 목록 |
| `global_embedding` | JSONB | `[64d]` 전체 취향 방향 벡터 (Global Pooling) |
| `projected_medoids` | JSONB | medoid의 CLIP 512d (`track_vectors_clip`) |
| `updated_at` | TIMESTAMPTZ | 마지막 갱신 시각 |

`POST /interest-profile`(JWT)은 수동 재계산 트리거 (디버그용).

### 변경 이력
- **2026-12-03** `/favorites/clustered`: Ward + 고정 거리 1.5 → 90곡이 48조각(1곡짜리 26개)으로 쪼개지고 잔여 곡이 한 그룹에 몰리던 문제 → 정규화 + silhouette 방식으로 변경
- **2026-12-30** 추천용(`recompute_clusters`)도 같은 함수로 통일. 기존: 최근 50곡, 정규화 없음, 고정 임계값 α=2.0
  → 예: 찜 85곡 유저가 사이트 9그룹 vs 추천용 23클러스터(1곡짜리 12개, medoid 40개) → 통일 후 9그룹·medoid 27개

---

## `/find-similar-tracks` — 단일 트랙 유사곡

검색 결과에서 트랙 탭 시 호출. SimGCL 임베딩 기반 유사곡 60개 후보에서 랜덤 샘플.
`/next-track`과 달리 candidate 필터 없이 전체 트랙 대상 검색.

---

## 프리페치 (클라이언트)

재생 시작 직후 `/next-track`, `/dynamic-next`를 백그라운드로 미리 요청.
버튼 클릭 시 이미 완료된 Promise/Task를 즉시 소비 → API 왕복 30~40ms가 체감에서 사라짐.

- **웹**: `_prefetchCache[endpoint:trackKey]` = Promise
- **iOS**: `prefetchedNextTracks`, `prefetchedDynamicTracks` + `prefetchedSongs` (MusicCatalogResourceRequest 결과도 미리 캐싱)
