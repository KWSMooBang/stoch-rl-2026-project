# T058 RoboTwin π0.5 residual RL — 1단계 결과와 2단계 계획

브랜치 `exp/robotwin-residual`(`origin/exp/dist-progress` 64344fc에서 분기). 1단계 GPU 사용 약 **0.85 GPU-h**(상한 2.0), 모두 GPU 0.

## 1. 환경 설치
- 새 venv `/workspace/data0/t058/venv`: T022 ManiSkill venv(torch 2.11+cu126, openpi, sapien 3.0.1)를 복사하고 RoboTwin 의존성(mplib 0.2.1, open3d, zarr, av, openai, transforms3d)과 RLinf `install.sh`의 sapien/mplib 패치를 적용했다. ManiSkill venv는 손대지 않았다.
- CuRobo, pytorch3d는 설치하지 않았다. 설정이 `planner_backend: mplib`이고, 실행 경로는 mplib TOPP만 쓴다(import 경고만 나옴). apt 패키지나 새 컨테이너는 필요 없다.
- RoboTwin `RLinf_support` 브랜치(dca9ec6)와 asset(embodiments, objects, background_texture, 압축 해제 뒤 16 GB)은 `/workspace/data0/t058/RoboTwin`에, ckpt(8.5 GB)는 `/workspace/data0/t058/ckpt`에 있다. `/workspace/data0`은 별도 디스크(1.8 TB 여유)다. 합계 약 36 GB(venv 11 GB 포함)다.

## 2. base 확인과 과제 선택
- RLinf HF에 공개된 π0.5 RoboTwin SFT는 **`RLinf-Pi05-RoboTwin-SFT-adjust_bottle` 하나뿐**이다(그 밖에는 π0 adjust_bottle, OpenVLA-OFT 7개 과제, Lingbot이 있다). 그래서 과제 후보 대신 같은 과제의 **환경 설정 후보**를 쟀다.
- 측정: 128개 held-out seed(RLinf `eval_seeds.json`의 adjust_bottle success_seeds 앞 128개) 가운데 앞쪽 seed, π0.5 noise는 (seed, 결정)마다 고정, 200 action(50×4 결정).

| 설정 | n | once | end |
|---|---|---|---|
| clean(RLinf 문서 `demo_clean`) | 64 | 0.859 ± 0.043 | 0.844 |
| clutter(책상 잡동사니만) | 32 | 0.812 | 0.812 |
| **rand(RoboTwin domain randomization: 배경, 잡동사니, 조명, 책상 높이 — RLinf `env/robotwin_adjust_bottle.yaml` 기본값)** | **64** | **0.500 ± 0.063** | **0.484** |
| rand, train seed 0–63 | 64 | 0.500 | 0.500 |

- clean 0.859는 RLinf가 보고한 85.94%를 재현한다. **선택: adjust_bottle + rand**(0.50, 30–70% 범위 안). 과제가 1개뿐이고, 2번째 과제는 π0.5 SFT가 없어 불가능하다.
- clean에서 성공은 모두 3번째 결정(action 100–150)에서 처음 일어났다. 4번째 결정에서 새로 성공한 episode는 없다.

## 3. residual 이식 설계 (`vla_residual/rt_core.py`)
- **행동 공간**: aloha-agilex 14차원, **절대 관절 위치 목표**다([왼팔 관절 6개(rad), 왼 gripper(0 닫힘…1 열림), 오른팔 6, 오른 gripper]). RoboTwin은 chunk 전체를 경로 압축 + TOPP(250 Hz)로 한 궤적으로 실행한다. URDF 관절 한계는 ±10 rad(사실상 없음)이고, gripper만 [0,1]이다.
- **residual**: a = clip(a_base + α⊙tanh(u)), 같은 Δ를 chunk 전체에 적용, u ~ N(μ_ψ(o), σ²), log σ −1.5, 마지막 층 0 초기화(E2 그대로). clip 범위는 [min(lo, a_base), max(hi, a_base)]로 넓혀 **u=0이면 정확히 base**다. base chunk의 5.7%가 gripper [0,1]을 벗어나서 넓혔다.
- **α 근거**(ManiSkill의 수작업 상한 대신): clean base 256 chunk의 chunk 안 관절 변화폭(max−min)의 q90을 두 팔 중 큰 값으로 잡고 0.1을 곱했다 → 관절 [0.08, 0.23, 0.21, 0.23, 0.04, 0.08] rad, 양팔 같음. gripper 0.5(열림/닫힘 절반). log σ −1.5(σ_u≈0.22)에서 어깨 0.23×0.22≈0.05 rad ≈ 팔길이 0.5 m에서 약 2 cm이다. ManiSkill E2의 초기 탐색 크기(0.02 m/step × 5 step × 0.22 ≈ 2.2 cm)와 맞춘 값이다. 변화폭 분포는 양봉형이다(움직이는 팔 q90 약 2 rad, 쉬는 팔 q50 0.01 rad).
- **chunk/결정**: π0.5 horizon 50, **50개 모두 실행**(RLinf SFT 평가 프로토콜, 아래 일치 검증의 기준). 결정 4개 × 50 = 200 action(RoboTwin step_lim). RL step = 결정이고 episode당 4 step이다(ManiSkill 16). E=25(8결정)는 base 분포가 바뀌므로 재지 않았다.
- **관측**(OBS_DIM 2105) = [π0.5 VLM 17층 head 카메라 image token 256개 평균, 표준화(train seed 64 ep × 4 결정 = 256개 통계, `feat_stats_rt_vlm17_head.npz`) clip ±5 | qpos 14 | base chunk 요약 (a_base[k]−qpos)/[0.2 rad, gripper 1], k∈{0,25,49} → 42 | t/T].
- **보상과 성공**: stock RoboTwin은 첫 성공에서 성공을 latch하고 이후 action을 실행하지 않는다. 그래서 RLinf의 success_at_end가 항상 once와 같다. 여기서는 `check_success`를 감싸 sim step마다 성공을 기록하되 실행은 멈추지 않는다. once = 어느 sim step에서든 성공, end = 마지막 sim step의 성공이다. train 보상은 첫 성공 결정에 +1을 주고 종료한다(E2). eval은 ignore_terminations로 4결정을 모두 실행한다.
- **instruction**: stock RLinf/RoboTwin은 reset 때 *이전 seed*의 episode info(잡을 팔, 병 모델)와 seed 없는 전역 RNG로 지시문을 만든다(공유 args에 thread race도 있다). 여기서는 새 seed의 `get_info()`로 seed별로 결정적인 지시문을 만든다.
- **GRPO group 재현**: group의 8 env가 같은 RoboTwin seed로 reset한다. 검증 결과 seed 2개에서 8 env의 state, head/wrist ray-traced 이미지, 병 pose, 지시문 **차이가 모두 0**이었다(`group_check.json`). train seed는 `train_seeds.json` success_seeds 1000개에서 균등하게 뽑고, held-out은 eval seed 128개다(겹치지 않음).
- **π0.5 noise**: eval은 (seed, 결정, rep)마다 고정이라 base와 짝지어 비교할 수 있다. train은 env generator에서 뽑는다.
- **렌더링**: RoboTwin은 sub-env마다 ray tracing(32 spp + OIDN)으로 렌더러를 하나씩 만든다. GPU 0에서 env당 약 1.4 GB라 **env 8개가 상한**이다(16개는 OOM, 8개 + π0.5 + RLinf actor 최대 20.7 GB). SFT 데이터가 이 렌더러로 만들어졌으므로 바꾸지 않았다. `clear_cache_freq` 1→8로 reset 시간이 반으로 줄고(8 env 55 s → 25 s) 결과는 24/24 같다(`RT_CLEAR_CACHE_FREQ=8`, run_t058.sh 기본값).

## 4. 검증
- **residual 0 = base**: RLinf env wrapper(`ResidualRoboTwinEnv`, u=0)와 직접 base 경로를 같은 seed·noise로 돌렸다. rand 16 episode에서 once/end **16/16이 일치**했다(0.625 둘 다). clear_cache 8 경로도 24/24 일치.
- **1 업데이트 smoke**(RLinf 전체 경로, train 8 env + held-out 8 ep, `vla_residual/smoke_t058.sh`):
  - GRPO: rc 0, 148 s, held-out 0.875(base 같은 8 seed 0.875), approx_kl 0.042, VRAM 최대 20.4 GB
  - PPO: rc 0, 175 s, held-out 0.875, VRAM 최대 20.7 GB
- 시간(8 env, rand, cache 8): reset 약 25 s + 결정당 sim 3.4 s + π0.5 0.5 s ≈ **episode당 5 s**.

## 5. 비용 추정과 2단계 제안
- ManiSkill 0.12M step = 27 업데이트 × 64 episode ≈ 1,730 episode다. RoboTwin에서는 episode 단위로 맞춘다(결정 단위로 맞추면 episode가 4배라 비용이 너무 크다).
- 설정: train 8 env × rollout_epoch 8 = 업데이트당 64 episode(GRPO 8 group × 8, E2와 같음). global batch 64 transition × 4 minibatch(256 transition/업데이트), update_epoch 4, lr 1e-4, 27 업데이트. 평가는 9 업데이트마다 held-out 128 episode(8 env × 16).
- run당: 학습 1,730 ep × 5 s ≈ 2.4 h + 평가 3–4회 × 128 ep(약 0.18 h) ≈ 0.6 h + 시작 → **약 3.1 GPU-h/run**
- 2단계 합: GRPO s0 + PPO s0 ≈ 6.2 GPU-h + base held-out 128 보충(64 ep, 0.1) ≈ **6.3 GPU-h**(GPU 0 순차라 벽시계도 약 6.5 h). 축소안: 18 업데이트(≈1,150 ep)면 run당 약 2.2, 합 4.5 GPU-h다.
- 평가: held-out 128 seed, base와 같은 seed·noise로 짝지어 once·end 비교(McNemar/bootstrap).
- run_id: `t058-adjust_bottle-grpo-s0`, `t058-adjust_bottle-ppo-s0`(sparse, E2 설계). 하네스 제출은 GPU 0이 가장 낮은 빈 GPU일 때만, `run_t058.sh`는 GPU 0이 아니면 CUDA 전에 exit 3 → `-rN` 재제출.

## 6. 주의
- RoboTwin에서는 결정이 4개뿐이고 성공이 3번째 결정에 몰려 있다. ManiSkill(16결정)보다 credit assignment 단위가 거칠다. "단일 chunk 수정은 base가 흡수한다"는 교훈의 영향이 다를 수 있다.
- base end−once 차이가 작다(clean 0.844/0.859, rand 0.484/0.500). adjust_bottle 성공 = 병을 들고 있는 상태라 성공 뒤 무너짐이 적다. end 문제는 ManiSkill보다 약하게 나타날 수 있다.
- 탐색 noise의 영향: smoke train 성공률은 GRPO 0.50, PPO 0.625(n=8)로 base 0.50과 비슷했다. ManiSkill만큼 크게 떨어지지 않을 수 있다(n이 작아 확정할 수 없음).
- `GPU0_RESERVED`는 2단계까지 유지한다(L1이 GPU 0을 풀라고 하면 지운다).

## 7. 2단계 제출 기록 (2026-12-03)
- GO(19:01): GRPO → PPO, 27 업데이트, 상한 6.8 GPU-h.
- base held-out 128 보충: 128 seed 전체 **once 0.500, end 0.484**(`base/base_heldout128_rand.jsonl`), 0.11 GPU-h.
- `t058-adjust_bottle-grpo-s0`(0.31 GPU-h): 3번째 업데이트에서 VRAM 최대 24.2/24.6 GB라 L2가 중지했다. `-r1`(0.13): clear_cache 4로 바꿨지만 첫 actor 학습 단계에서 OOM이 났다. 원인은 env worker가 rollout epoch마다 약 19→24 GB까지 커지는 것이다(RLinf worker 컨텍스트가 독립 실행보다 약 2 GB 더 씀).
- 수정: π0.5 호출 뒤 `torch.cuda.empty_cache()`(출력 불변), π0.5 micro-batch 8→4, clear_cache 8로 복귀. 실규모 1 업데이트 test(0.12 GPU-h)에서 최대 22.3 GB, rc 0, eval 8/8이 base와 같았다.
- `t058-adjust_bottle-grpo-s0-r2`가 19:47부터 GPU 0에서 돌고 있다(2 업데이트 뒤 최대 21.6 GB, 약 5.3 분/업데이트 → 약 3.0 GPU-h 예상). PPO `t058-adjust_bottle-ppo-s0`는 chain(`submit_t058.sh`)이 GRPO가 끝난 뒤 제출한다.
- 예산: 2단계 하네스 밖 사용 0.23, 실패 run 0.44. chain 상한 파일 `/outputs/StochRL/t058/BUDGET` = 6.57(=6.8−0.23)이고 제출 때마다 다시 읽는다. GRPO 실제 사용이 2.93 GPU-h를 넘으면 PPO(추정 3.2)는 SKIP된다. 그러면 L1이 BUDGET 값을 올리면 된다(예 7.1).
- 주의: π0.5 micro-batch가 base 측정(8)과 run(4)에서 다르다. bf16 배치 연산 차이로 noise 수준의 불일치가 생길 수 있다. 짝 비교 전에 base 128을 micro-batch 4로 다시 재는 것(0.2 GPU-h)을 권한다.
