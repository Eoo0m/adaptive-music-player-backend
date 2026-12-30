# [임시] 문서 재구성 계획

> 2026-12-30 작성. 아직 진행 전 — 결정 사항(맨 아래) 확정 후 시작.
> 완료되면 이 파일은 삭제.

---

## 현재 문제

1. **같은 문서가 두 군데**: `backend/docs/` ↔ `caro/docs/backend/`, `ml_pipeline/experiments.md` ↔ `caro/docs/ml/experiments.md`가 수동 복사본 → 한쪽만 고치면 어긋남
2. **중앙 문서(`caro/docs`)가 git 밖** — 변경 이력·백업 없음
3. **운영과 다른 내용**
   - CLAUDE.md: 웹이 "바닐라 JS" → 실제로는 React+TS (`adaptive-music-player/react-app/`, 12/29)
   - 학습 코드 위치 `dynplayer/src` → 실제 `ml_pipeline/src`
   - `docs/architecture.md`의 ML 모델 섹션 등
4. **백엔드 CLAUDE.md에 iOS·웹 설명까지 섞여 있음** (레포별 내용 + 전체 구조가 한 파일)
5. **크롤러(`caro_crawler`)가 git 밖**, 안에 `oauth.json`, `browser_auth.json` 등 인증 파일
6. **정리 안 된 폴더**: `adaptive-music-player-react`, `adaptive-music-player-backup-20261229`, `caro-app`(Expo, 10월 이후 멈춤), `dynplayer`(옛 학습 폴더), `caro_md`

---

## 원칙

1. **문서는 해당 코드와 같은 레포에** — 사본 금지. 코드 고치는 커밋에서 문서도 같이 수정
2. **전체 구조는 `caro/CLAUDE.md` 하나** — Claude Code는 상위 폴더의 CLAUDE.md까지 자동 로드 → 어느 레포에서 작업해도 전체 구조가 같이 로드됨
   - 한계: 레포 하나만 클론하는 환경(GitHub, 클라우드 세션)에선 상위 파일이 없음 → `caro/`를 문서 전용 git 레포로 만드는 것 추천
3. **레포마다 같은 틀**
   - `CLAUDE.md`: 짧게 — 그 레포의 규칙·함정 + docs 링크
   - `README.md`: 사람용 — 무엇인지, 실행, 배포
   - `docs/`: 상세

---

## 목표 구조

```
caro/
├── CLAUDE.md                ← 전체 구조 (모든 레포 작업 시 자동 로드)
├── docs/                    ← 전체 문서 상세 (git)
│   ├── system-map.md        레포 목록·경로·상태·도메인·서버
│   ├── data-flow.md         crawler → ml_pipeline → DB/모델 파일 → backend → 웹/iOS
│   ├── contracts.md         레포 간 약속: API별 호출 클라이언트,
│   │                        DB 테이블별 쓰는/읽는 레포, 모델 파일 위치
│   ├── change-checklists.md 레포를 넘나드는 변경 체크리스트
│   └── glossary.md          medoid, SimGCL, CLIP, 엔티티/무드 등
│
├── adaptive-music-player-backend/
│   ├── CLAUDE.md            백엔드 규칙만 (pgvector 연산자, TABLE_SUFFIX, await 필수 등)
│   └── docs/
│       ├── setup.md         .env, 로컬 실행, 배포, 서버, 버전 고정(httpx 등)
│       ├── architecture.md  모듈 구조, 서버 시작 준비 과정, 모델 로딩, 캐시 3종
│       ├── db.md            테이블, 인덱스, pgvector 규칙
│       ├── api/             도메인별 1파일: search, recommend, favorites-clusters,
│       │                    music-map, playlist, history-log-comments, auth
│       │                    (API마다 인증, 요청/응답, 처리 흐름, 쓰는 테이블, 호출 클라이언트)
│       ├── changelog.md
│       └── issues.md        알려진 문제·남은 작업 (changelog "남은 이슈" 이동)
│
├── ml_pipeline/docs/
│   ├── pipeline.md          v2 단계(1_crawl~6_deploy)별 입력/출력
│   ├── models.md            SimGCL, CLIP, intent, two-tower 구조·차원
│   ├── results.md           모델별 최고 성능 요약 (experiments.md는 자동 기록 로그로 유지)
│   └── deploy.md            재학습 → 서버 반영 체크리스트
│                            (clip_best.pt, caption_embs, query_mood_cache, 캐시 비우기)
│
├── adaptive-music-player/docs/   architecture, 컴포넌트, 상태/캐시, API 사용처, Cloudflare 배포
├── caro_app_swift/docs/          architecture, screens(SCREENS.md 이동), 최적화, API 사용처, 위젯/딥링크
└── caro_crawler/docs/            수집 대상, 스크립트, 출력 파일, DB 업로드(build_db, upload_tracks_261128)
```

### `change-checklists.md` 예시
- API 응답 형식 변경 → Swift `Models.swift` + 웹 `api/index.ts` + 백엔드 `docs/api/*`
- CLIP 재학습 → 서버 모델 파일 교체 + `query_mood_cache` 재구축 + `user_query_suggestions` 비우기 (한 세트)
- `TABLE_SUFFIX` 변경 → 크롤러 업로드 + 인덱스 + 백엔드 `.env`

---

## 진행 단계

| 단계 | 작업 | 비고 |
|---|---|---|
| 1 | `caro/CLAUDE.md` + `caro/docs/` 전체 문서, 각 레포 빈 틀 | 결정 사항 먼저 확정 |
| 2 | **백엔드**: `docs/api/*` 코드 기준 재작성, CLAUDE.md에서 클라이언트 내용 분리 | 2026-12-30에 전체 코드 검토함 |
| 3 | **ml_pipeline**: pipeline, models, results, deploy | `pipeline/`(v1)은 archive |
| 4 | **Swift, 웹**: `caro/docs/frontend-*`를 각 레포로 이동하며 갱신 | 웹은 React 기준으로 새로 |
| 5 | **크롤러**: git 초기화 + 인증 파일 `.gitignore` + docs | 인증 파일 절대 커밋 금지 |
| 6 | 정리: `caro/docs` 옛 사본 삭제, 안 쓰는 폴더 archive | 삭제 전 목록 확인받기 |

## 문서가 다시 낡지 않게
- 각 레포 CLAUDE.md에 규칙: "API·테이블 변경 시 해당 `docs/` + `caro/docs/contracts.md`를 같은 커밋에서 수정"
- 각 문서 맨 위에 `마지막 검증: 날짜 / 커밋`

---

## 시작 전 결정할 것

1. **웹 운영 레포**: `adaptive-music-player`(안에 `react-app/`) / `adaptive-music-player-react` / 백업 폴더 중 어느 것?
2. **`caro/`를 문서 전용 git 레포로?** (하위 레포 폴더는 `.gitignore`로 제외) — 추천
3. **`caro-app`(Expo), `dynplayer`, `caro_md`, 백업 폴더**: archive 표시만? 문서에서 제외?
4. **크롤러 git 레포화** (인증 파일 제외) 해도 되는지
