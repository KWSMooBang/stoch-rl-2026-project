# T053 특권 상태 입력 진단 — plan (제출 전)

브랜치 `exp/oracle-input`(`origin/exp/dist-progress` 1885535에서 분기). worktree `/workspace/StochRL/.claude/worktrees/oracle-input`.
질문: GRPO residual(E2)의 once가 0.75 근처에서 멈추는 원인이 입력 표현(VLM 17층 image token 전역 평균)인가, 알고리즘·탐색인가.
E2와 다른 점은 actor 입력에 정답 기하 8차원을 덧붙인 것 하나다.

## 1. 구현
### 특권 벡터 (`vla_residual/core.py` `oracle_vec`, 플래그 `vla_residual.obs_oracle`)
- `states` = E2의 2092열 그대로 + 8열(열 2092–2099, t/T 열 뒤). 합계 2100이다.

| 열 | 값 | 단위 |
|---|---|---|
| 2092–2094 | 10·(tcp − carrot) | dm, world |
| 2095–2097 | 10·(carrot − plate) | dm, world |
| 2098 | is_src_obj_grasped 현재값(`agent.is_grasping(선택된 carrot)`) | 0/1 |
| 2099 | 10·(carrot_z − plate_z) | dm |

- 값은 T052 `dist_progress(env)`의 carrot·plate·tcp·g를 그대로 쓴다.
  - carrot·plate는 evaluate()와 같은 선택 actor다. TCP = `ee_gripper_link`다.
  - 읽기만 하고 sim을 진행시키지 않는다.
- 계산 시점은 obs가 가리키는 결정 경계 상태다.
  - reset 직후
  - 매 결정의 K=5 sim step 뒤(auto-reset 전, final_observation 포함)
  - 부분 reset 뒤
- 마지막 열은 2097열(carrot−plate z)과 같은 값이다. 명세의 두 항목을 그대로 따랐다.
- 기본값 `obs_oracle: False`를 `configs/env/vla_residual_putonplate.yaml`에 선언했다. False면 새 코드는 실행되지 않는다.
- train·eval 두 split 모두 켠다. `actor.model.obs_dim=2100`.
  - 첫 linear만 [256, 2100]이 되고 RLinf 기본 orthogonal init(std √2)을 전체 행렬에 적용한다.
  - 마지막 층 0 초기화(`vr_init.zero_last`)와 log σ −1.5는 유지한다. 따라서 시작 정책 = B0다.
  - 참고: 첫 층 행렬 모양이 달라 같은 seed에서도 E2와 초기 가중치 값이 다르다. 출력은 0 초기화라 시작 정책은 같다.

### 입력 블록별 가중치 norm 기록 (`vla_residual/rlinf_ext.py` `_wnorm_hook`)
- `+actor.model.vr_wnorm_blocks=[2048,8,35,1,8]`(VLA / qpos / base chunk / t / oracle)이 있을 때 `backbone[0]`에 forward pre-hook을 단다.
- 가중치가 바뀔 때마다 `$RUN_DIR/wnorm.jsonl`에 블록별 Frobenius norm과 열당 RMS(= fro/√열수)를 한 줄씩 쓴다.
  - rollout worker: 업데이트마다 1줄(0번 = init)
  - FSDP actor: optimizer step마다
- rollout worker의 init 가중치를 `wnorm_init_w_<pid>.npy`로 저장한다.
  - 그러면 `t053_metrics`가 체크포인트(9·18·27)마다 블록별 drift ‖W_N − W_init‖/√열수와 oracle/VLA drift 비를 계산할 수 있다.
  - 비 > 1이면 업데이트가 입력 차원당 oracle 열을 VLA 열보다 더 많이 움직인다는 뜻이다.
- 학습에는 영향이 없다(예외는 잡아서 무시한다).

### 그 외 E2와 동일
- t022_grpo config 그대로다.
  - group 8, sparse 첫 성공 +1 후 종료, α(0.02 m/step 등), lr 1e-4, log σ −1.5
  - rollout 2×32 env × 16 결정, 27 업데이트(≈0.12M step)
  - held-out 128 평가 9 업데이트마다, π0.5 eval noise 고정(rep 0)
  - seed 규칙 actor.seed = env.train.seed = 0
- 로그 전용 추가(T052 GRPO와 같다): `log_rollouts`, `save_interval=9`, eval `dist_log`(held-out 실패 pT).
- 실행: `vla_residual/run_t053.sh 0`.

### GPU 가드
- 2026-12-01 L1 수정을 반영했다: 허용 GPU는 {0, 2}다. GPU 1은 lab_UNITAS-RL이 쓰고, 3 이상은 금지다.
- `run_t053.sh`는 CUDA 전에 CUDA_VISIBLE_DEVICES ∉ {0,2}이면 exit 3으로 끝낸다.
- `run.sh`와 `repcritic/rc_common.py`의 "0/1 전용" 가드는 `VR_ALLOWED_GPUS`(기본 "0,1", T053은 "0,2")로 일반화했다. 기본 동작은 같다.

## 2. 학습 전 검증 (전부 통과)
### 2a. env 검사 — `/outputs/StochRL/t053/val/env.json` (`validate_t053.py`, GPU 2, 486 s)
- 조건: train split, 32 env, group 8, rollout 2개(64 episode). seed·u를 같게 두고 A off → B on → C off 순서로 돌렸다.
- 그 뒤 eval split on을 held-out 32 episode × 16 결정, u = 0으로 돌렸다.

| 검사 | 결과 |
|---|---|
| (1) off obs 차원 2092 / on 2100 | 예 / 예 |
| (1) B·eval 안의 모든 결정 경계(51회)에서 플래그를 끄고 `_obs()`를 다시 계산 → B의 `states[:, :2092]`와 비트 동일 | 예 (train·eval 모두) |
| (1) 보상 sparse {0,1} (A, B, C) | 예 |
| (1) run 간 일치(첫 2092열 obs 행 / term / reward): A–C(off–off) | 0.778 / 0.999 / 0.999 |
| B–C(on–off) | 0.973 / 1.0 / 1.0 |
| (2) 특권 벡터 vs 손 계산. 손 계산은 다른 접근 경로다: evaluate() extra_stats carrot·plate 위치, 팔 컨트롤러 ee_pose, env별 python 루프 `is_grasping`. 대상은 train 17×64 = 1088 상태 | 최대 오차 6.2e-7 dm, grasp 정확히 일치 |
| 같은 검사, eval 17×32 = 544 상태 | 최대 오차 9.7e-8 dm, grasp 정확히 일치 |

- obs 행 일치율 해석
  - 첫 run(A)이 나머지와 다른 것은 off–off(A–C)에서도 같다. T049·T052 검증과 같은 숫자(0.778 / 0.973)다.
  - 이것은 run 간 PhysX/π0.5 비결정성이고, 새 코드 때문이 아니다.
- "플래그 off = E2 비트 동일"의 근거는 셋이다.
  - (i) off이면 새 코드 경로를 타지 않는다.
  - (ii) on이어도 첫 2092열은 같은 상태에서 off 계산과 비트 동일하다.
  - (iii) 위 run 간 일치율이 off–off 바닥과 같다.
- 특권 벡터 크기
  - eval(u=0, held-out): |tcp−carrot| 열 중앙값 0.1–0.3 dm, |carrot−plate| xy 범위 ±1.6 dm, grasp 비율 0.11.
  - train(탐색 잡음): carrot이 탁자 밖으로 떨어진 상태도 있어 범위가 ±9 dm까지 넓다.
- 검증 JSON의 열 이름 일부가 중복 키라 6개만 보인다. y, z 열이 덮였다. 오차는 전체 최대값이 기준이라 판정에는 영향이 없다. 코드의 이름은 이후 수정했다.

### 2b. smoke (1 업데이트, eval 32, GPU 2, 260 s) — rc 0
- train·eval env 모두 `obs_oracle=True ... states dim 2092 + 8`. 2100차원 MLP가 학습·평가했다.
- held-out 32: once 0.719. train once 0.109. sparse zero-adv group 비율 0.625.
- wnorm.jsonl
  - rollout worker 2줄(init, 업데이트 1 뒤), actor 16줄.
  - 열당 RMS init: VLA 0.4939 / qpos 0.4830 / base 0.4933 / t 0.5216 / oracle 0.4959. 업데이트 1 뒤 oracle 0.4964.
  - 체크포인트 global_step_1의 블록 norm과 rollout 줄이 일치했다.
- metrics.json["t053"]가 생성됐다.
- init 가중치 저장(`wnorm_init_w_*.npy`)과 drift 계산은 smoke 뒤에 추가했다. CPU 단위 검사(MLP 실물 + hook + t053_metrics)로 확인했다.

## 3. run과 GPU
| run_id | 내용 | 추정 |
|---|---|---|
| `t053-oracle-grpo-s0` | E2 + 특권 입력 8차원, seed 0 | 1.25 GPU-h (T052 GRPO 실측 1.22) |

- `vla_residual/submit_t053.sh`는 아래 조건이 모두 맞을 때만 제출한다.
  - (a) GPU 2 사용 < 1000 MiB
  - (b) `t05[3-6]-*` STATUS 중 queued·running이 0개
  - (c) 가장 낮은 빈 GPU가 0 또는 2
- 20 s 뒤 `/outputs/StochRL/gpu2.lock`을 잡고 다시 확인한 뒤 제출한다.
- 거부(exit 3)되면 `-rN`으로 재제출하고, OOM이면 1회 재제출한다.
- 검증·smoke는 하네스 밖에서 `flock /outputs/StochRL/gpu2.lock`과 "GPU 2 여유 ≥ 18 GB" 조건 아래 돌렸다(L1 지시 2026-12-01).
  - 첫 val 시도는 다른 세션 프로세스(15 GB)와 겹쳐서 내가 kill하고 다시 돌렸다.

## 4. 판정 (사전 등록, 명세 그대로)
- 비교 기준: E2 s0 0.742/0.625. E2 3 seed는 0.742·0.820·0.695, 평균 0.752/0.662다.
- once ≥ 0.80: 표현이 병목일 가능성이 크다. s1·s2는 L1이 결정한다.
- once ≤ 0.76: 표현만의 문제가 아니다(알고리즘·탐색).
- 그 사이 값은 L1이 결정한다.
- 보조 근거: 블록별 drift 비(oracle/VLA)와 oracle 열 norm 추이. 정책이 특권 벡터를 실제로 쓰는지 본다.

## 5. 예산 (상한 1.6 GPU-h, BUDGET-CHECK 없음)
| 항목 | GPU-h |
|---|---|
| 실패 시도: GPU 가드 rc_common 3 s + smoke 25 s, 겹쳐서 kill한 val 약 100 s | 0.04 |
| val 490 s + smoke 260 s | 0.21 |
| t053-oracle-grpo-s0 | 1.25 (추정) |
| 합 | 1.50 |
