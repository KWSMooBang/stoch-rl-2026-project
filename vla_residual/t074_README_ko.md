# T074 rollout 영상 (발표용)

같은 초기 상태에서 **고정된 π0.5 base는 실패**하고 **π0.5 + residual(GRPO)은 성공**하는 장면을 좌우로 나란히 붙였다.
모든 영상은 MP4(H.264, yuv420p, 30 fps, 1316×602)이고, 같은 이름의 GIF(폭 960, 5 MB 이하)가 함께 있다.

## 발표 추천 순서

| 순서 | 파일 | 장면 | 결과 (base / residual) | 한 줄 설명 |
|---|---|---|---|---|
| 1 (주 영상) | `rt_seed100100042_side_by_side.mp4` | RoboTwin adjust_bottle+DR, seed 100100042 | Fail / Success | base는 병을 잡지 못하고 밀기만 해서 병이 누운 채로 끝난다. residual은 같은 접근에서 병을 잡아 세워 든다 (T064·T073 구제 사례와 같은 seed) |
| 2 | `ms_eid467203_side_by_side.mp4` | ManiSkill PutOnPlate25, eid 467203 | Fail / Success | base는 인형에 다가갔다가 집지 못하고 빈 집게로 접시 위에 머문다. residual은 인형을 집어 접시에 올린다 (T064 구제 사례). 다른 시뮬레이터에서도 같은 효과가 난다는 것을 보여 줄 때 쓴다 |
| 3 (예비) | `rt_seed100100052_side_by_side.mp4` | RoboTwin, seed 100100052 (어두운 테이블) | Fail / Success | 같은 유형: base는 병을 넘어뜨리고, residual은 잡아 올린다. 배경이 달라서 DR 아래에서도 같은 효과가 난다는 것을 보여 주기 좋다 |
| 4 (예비) | `rt_seed100100033_side_by_side.mp4` | RoboTwin, seed 100100033 (초록 테이블) | Fail / Success | 같은 유형이고, base는 병을 집게 앞에 넘어뜨린다 |
| – | `rt_seed100100034_side_by_side.mp4` | RoboTwin, seed 100100034 | Fail / Success | **33과 초기 장면이 같다** (아래 주의 참고). 발표에는 33이나 34 중 하나만 쓴다 |

- RoboTwin 영상은 약 10 s(시뮬레이션 8.1 s 실시간 + 끝 프레임 2 s 정지)이고, ManiSkill 영상은 약 18 s(16 s 실시간 + 2 s)이다.
- 썸네일: `*_thumb_base.png`, `*_thumb_residual.png`(오버레이 없는 원본 프레임), `*_thumb_pair.png`(라벨이 붙은 한 쌍). 대표 프레임은 residual이 처음 성공하고 0.5 s 뒤이며, base도 같은 시각의 프레임을 쓴다.
- `headcam/rt_seed*_side_by_side_headcam.mp4`: RoboTwin을 head 카메라(정책 입력과 같은 시점, 640×480)만으로 만든 판이다. 병을 들어 올리면 시야 밖으로 나가서 끝 프레임이 빈 테이블로 보이므로, 주 영상은 제3자 시점을 쓰고 head 카메라는 왼쪽 아래 작은 창으로 넣었다.

## 화면 구성

- 왼쪽 위 라벨 "Frozen VLA (base)", 오른쪽 위 라벨 "VLA + residual (GRPO)".
- 주 화면 (RoboTwin): 로봇 맞은편에서 테이블을 보는 640×480 제3자 시점 카메라. 정책은 이 카메라를 보지 않는다. 왼쪽 아래 작은 창은 정책 입력과 같은 head 카메라 시점이다.
- 주 화면 (ManiSkill): 정책 입력 카메라 `3rd_view_camera`(640×480, 실제 사진 배경 overlay). 왼쪽 아래 작은 창은 overlay가 없는 시뮬레이터 렌더 카메라다.
- 결정 경계: 오른쪽 위 `chunk k/N`, 아래 진행 막대의 노란 눈금, 새 chunk가 시작될 때 왼쪽 위에 잠깐 뜨는 "new chunk k" 표시. RoboTwin은 4 chunk × 50 행동이고, ManiSkill은 16 chunk × 5 제어 스텝(5 Hz)이다.
- 테두리는 그 순간 성공 판정(check_success / evaluate)이 참일 때 초록색이 된다. 끝 프레임의 Success / Fail은 평가 지표인 success_once이다. 다섯 장면 모두 success_at_end도 같은 값이다.

## 정책과 설정 (평가와 같음)

- RoboTwin: base = residual 0, residual = T065 GRPO s0 업데이트 30 (`/workspace/data0/t065/.../global_step_30`, 읽기만 함). DR rand, VLA noise rep 0(seed와 decision으로 정해지는 π0.5 noise), residual은 평균 행동이고, 4 decision을 모두 실행한다(ignore_terminations). 환경 클래스(`rt_core.ResidualRoboTwinEnv`)는 바꾸지 않았고, seed만 고정했다.
- ManiSkill: base = residual 0, residual = T022 E2 GRPO s0 업데이트 27 (`/outputs/StochRL/runs/t022-grpo-s0/.../global_step_27`, T064 ms-g0와 같다). eval seed 1000, 32개 병렬 slot이고 held-out id[:32] 중 eid 467203은 slot 30이다. noise rep 0, residual은 평균 행동이다.
- seed 선택: 지시받은 seed 100100042에서 base 실패와 residual 성공이 재현되었으므로 그대로 썼다. 예비 후보는 T073 u30 평가(`t070-pi05-grpo-s0-u30eval`)와 base 평가(`t059/base`)에서 base 실패·GRPO 성공인 31개 seed 가운데 골랐다. 조건은 (1) 다른 u30 run 6개(GRPO·PPO 각 3 seed)에서도 모두 성공하고, (2) T064 decision log가 있으며(앞 64개 seed), (3) base가 병을 들어 올리지 못한 경우(병 높이 변화 < 4 cm)이고, (4) residual이 일찍(3번째 chunk에서) 성공한 경우다. 이 조건에 맞는 seed가 52와 33이다. 34는 4번째 chunk에서 성공한다.

## 검증 (`checks.json`)

- 렌더 on과 off에서 결과가 같다: 다섯 장면 모두 base와 residual 각각 render 0과 1의 success_once / success_at_end가 같다. RoboTwin은 실행 행동까지 render 0과 1이 bitwise 같다.
- 평가 로그와의 일치:
  - RoboTwin base는 T064 decision log(`t064/eval/rt-base`)와 4 decision의 실행 행동이 4개 seed 모두 bitwise 같다.
  - RoboTwin residual은 결과(성공)는 T073 로그 및 T070 u30 평가와 같다. 다만 첫 decision의 u가 RLinf rollout worker의 값과 ~1e-7 다르고(MLP를 CPU나 GPU에서 따로 계산하기 때문이다. GPU로 바꿔도 bitwise로 같아지지 않았다), 그 차이가 물리에서 커져서 이후 행동이 최대 0.05–0.14 rad 다르다. RLinf 평가끼리도 이런 float 차이가 있다(T070: res_abs jitter).
  - ManiSkill base는 slot 30의 base chunk 16개가 T064 로그와 bitwise 같고, residual은 결과가 같으면서 float 차이만 있다. 32 slot 블록 전체 성공률은 render 0과 1에서 1/32씩 달랐다(base 0.750 대 0.719, GRPO 0.781 대 0.750). T064에서 이미 본 ManiSkill GPU 실행 간 비결정성(재평가 일치 60–64/64)과 같은 크기이고, 영상의 slot 결과는 같다.
- **주의 (seed 100100033)**: RoboTwin이 seed 33의 장면을 "물체 불안정"으로 거부하고 seed 34의 장면을 대신 만든다. 평가에서도 똑같이 일어난다(base 행동이 평가 로그와 bitwise 같음). 그래서 33과 34는 초기 장면이 같고, 지시문 문장과 π0.5 noise만 다르다.
- ManiSkill 물체: T064 요약에는 "당근"이라고 적혀 있지만, eid 467203의 실제 물체는 곰 인형이다(지시문 "put toy bear on plate"). 코드의 source object 이름이 carrot이어서 생긴 표기다.

## 렌더링 방법

- RoboTwin: 640×480 카메라 두 개(head 위치에 head 카메라와 같은 fovy 37°로 하나, 로봇 맞은편에 하나)를 새로 만들었고, 기존 observer 카메라도 함께 찍었다. 프레임은 task의 check_success를 감싼 hook에서 물리 스텝 4번마다(16 ms 간격) 찍는다. 정책이 보는 카메라는 건드리지 않는다. 원본 프레임은 `/workspace/data0/t074/rt/{base,grpo30}/s<seed>/{head,front,obs}/`에 있다.
- ManiSkill: 물리 substep(500 Hz) hook에서 20 스텝마다(25 fps) GPU 상태를 읽기만 하고 정책 카메라와 렌더 카메라를 찍는다. 원본 프레임은 `/workspace/data0/t074/ms/`에 있다.
- 코드는 브랜치 `exp/rollout-videos`의 `vla_residual/t074_render_rt.py`, `t074_render_ms.py`, `t074_compose.py`, `t074_make_videos.sh`, `t074_gpu.sh`, `t074_py.sh`, `t074_ms_py.sh`이다. 기존 스크립트는 고치지 않았다.
- GPU: 물리 GPU 1만 썼고(하네스 밖, `gpu1.lock`과 `/queue/locks/<uuid>.lock`을 잡고 시작 전 사용량 < 1000 MiB 확인), 합계 **0.418 GPU-h**다(`offharness.log`).
