# T069-pi0-seeds 계획 (2026-12-08)

## 목표
π0 base RoboTwin adjust_bottle(+DR)에서 GRPO와 PPO를 각 3 seed로 맞춘다. 지금 π0은 GRPO seed 0(t063-pi0-grpo-s0, 0.750/0.750, base 0.609 대비 +0.141) 하나뿐이다.
- "GRPO가 critic 없이 PPO와 같은 성공률"을 π0에서도 3 seed로 확인한다(GRPO − PPO, 같은 seed끼리 짝지음).
- GRPO 3 seed가 base보다 나은지 확인한다(짝지은 차이, 2단계 bootstrap).

## runs (5개, RUN_HOURS 4.5, GPU 0·1, T068 체인이 끝나면 GPU 2도)
| 순서 | run_id | algo | seed | 추정 GPU-h |
|---|---|---|---|---|
| 1 | t069-pi0-ppo-s0 | PPO | 0 | 3.45 |
| 2 | t069-pi0-ppo-s1 | PPO | 1 | 3.45 |
| 3 | t069-pi0-ppo-s2 | PPO | 2 | 3.45 |
| 4 | t069-pi0-grpo-s1 | GRPO | 1 | 3.2 |
| 5 | t069-pi0-grpo-s2 | GRPO | 2 | 3.2 |
GRPO seed 0은 T063의 t063-pi0-grpo-s0을 그대로 쓴다.

## 설정과 기준 run 대조 (overrides diff)
기준 run들이 남긴 `t059_overrides_seg1.txt`를 보면, 모두 config 파일 하나에 seed·GPU 배치·로그 경로만 바꿨다:
`~cluster.component_placement +cluster.component_placement={actor:G,env:G,rollout:G} runner.logger.log_path=… runner.logger.experiment_name=<id> actor.seed=S env.train.seed=S env.eval.seed=1000 runner.max_epochs=9|18|27`.
- t059-adjust_bottle-ppo-s0(sha 62658549), t062-ppo-s1·s2(sha 98c94003): `t059_ppo.yaml`.
- t063-pi0-grpo-s0(sha 0001032c): `t063_grpo.yaml`.

T069 run도 같은 override 목록을 쓴다(run_t069.sh = run_t063.sh와 같은 COMMON 목록). config는 다음과 같다.
- **GRPO** = `configs/t063_grpo.yaml` 그대로. 0001032에서 HEAD까지 `t063_grpo.yaml`, `rt_core.py`, `configs/env/*`, `t059_train.py`는 바뀌지 않았다(`git diff --stat 0001032 HEAD`: t069_ppo.yaml 추가, rlinf_ext.py에 포트 패치 추가뿐). 설정: log σ −1.5, α = 0.1 × q90(π0 base), 그리퍼 0.5, 27 업데이트 × 64 episode, G = 8(env 4 × 2 epoch, `seed_group: 8`), 관측 π0 VLM 17층 head image token 평균(`feat_stats_rt_pi0_vlm17_head.npz`).
- **PPO** = `configs/t069_ppo.yaml`. 이는 `t059_ppo.yaml`에서 세 줄만 바꾼 것이다: env 블록 `vla_residual_robotwin` → `vla_residual_robotwin_pi0`(train·eval), 그리고 experiment_name. value head(`add_value_head: True`), GAE(`adv_type: gae`, `loss_type: actor_critic`), loss 계수, 업데이트당 64 episode, 4 env × 16 epoch가 모두 π0.5 PPO와 같다. `t059_ppo.yaml`은 62658549·98c94003·HEAD에서 같다.
- `diff t069_ppo.yaml t063_grpo.yaml`(머리 주석 제외) = PPO와 GRPO의 고유 차이뿐이다: `group_size 1 / 8`, `adv_type gae / grpo`, `loss_type actor_critic / actor`, `add_value_head True / False`, env `seed_group`·`group_size`(GRPO 그룹용). residual actor(MLP, log σ, lr, α, 관측)는 같다.
- π0.5 PPO와 다른 점은 base 정책뿐이다: `RT_POLICY=pi0`(π0 SFT, 4 Euler step, max_token_len 48), 그리고 π0 env 블록의 α. α는 같은 0.1 × q90 규칙을 π0 base에 적용한 값이라 관절 3개가 0.01씩 다르다(0.22/0.24/0.05 vs 0.21/0.23/0.04). 이유: residual 크기를 base 분포에 맞추는 T058 규칙을 그대로 따랐고, t063-pi0-grpo-s0도 같은 α다.
- robotwin-more에만 있는 `alpha_scale` 키(T062)는 1.0이면 아무 일도 하지 않으므로 가져오지 않았다.

## 코드 (브랜치 exp/pi0-seeds, origin/exp/robotwin-pi0 ed48a13에서 분기)
- `rlinf_ext.py`: af4bde9의 `_patch_port_range`(`VR_PORT_RANGE`)만 가져왔다. af4bde9의 나머지는 run_t062/run_t065 수정이라 이 브랜치에는 해당 파일이 없다.
- `run_t069.sh` = run_t063.sh에서 다음만 바꿨다. 허용 GPU {0,1,2}(3 거부). GPU별 포트 블록(크기 3000): GPU 0 → 20000, 1 → 17000, 2 → 29000. Ray head는 블록 시작 포트, 그 위로 +1…+7 내부 포트, worker는 +100…+1499, RLinf gloo 포트는 +1500…+2999. ckpt는 `/workspace/data0/t069/ckpt_runs`, Ray tmp는 `/workspace/data0/t069/r`. PPO일 때 `t069_ppo`, GRPO일 때 `t063_grpo`.
- `t069_offrun.sh`: 하네스 밖 run 하나. `/outputs/StochRL/gpu<G>.lock`과 하네스 `/queue/locks/<uuid>.lock`을 run 내내 잡는다. lock을 잡은 뒤 GPU 사용량 < 1000 MiB를 다시 확인한다. 기록은 하네스와 같은 형식이다: runs/<id>/{STATUS,gpus,git_sha,git_dirty,patch.diff,meta.txt,cmd.txt,started_at,ended_at,stdout.log,metrics.json}, results.tsv 한 줄(.results.lock). ckpt에서 자동 재개하고, 실패는 run당 5회까지, 새 ckpt 없이 2회 연속 실패하면 정지한다. RUN_HOURS 4.5는 run 전체 wall 상한이다.
- `t069_chain.sh`: 대기열(PPO s0·s1·s2 → GRPO s1·s2), GPU당 worker 하나. GPU 2 worker는 `/outputs/StochRL/t068/chain.log` 마지막 줄이 `chain done`이 된 뒤에 들어온다. GPU가 바쁘면 10분 간격으로 다시 본다. 활성 T069 run이 없는데 2시간 넘게 기다리면 chain.log에 `[NEEDS-HUMAN]`을 남긴다. 예산: (기록된 T069 GPU-h + 활성 run의 남은 추정 + 새 run 추정) > `BUDGET`(17.5)이면 그 run을 SKIP한다. 대기열 순서상 GRPO가 먼저 빠진다.
- `t069_smoke.sh`: 1 업데이트 smoke(같은 lock들, GPU-h는 T069 로그에 합산).
- `t069_summary.py`: 짝지은 분석. 다섯 run이 끝난 뒤 L1이 실행한다.

## smoke (2026-12-08 21:19–21:28, GPU 0과 1에서 동시에, PPO seed 0, 1 업데이트 + eval 4 ep)
| GPU | RLinf rc | value_loss | explained var | 피크 VRAM | 포트 |
|---|---|---|---|---|---|
| 0 | 0 | 0.068 | 0.401 | 17.1 GB | 20000–22999 (gloo 21500–22999) |
| 1 | 0 | 0.101 | 0.278 | 17.6 GB | 17000–19999 (gloo 18500–19999) |
- run_t069.sh의 종료 코드 6은 "마지막 ckpt 없음" 때문이다. 1 업데이트라 저장 주기 3에 닿지 않아 생기는 예상된 값이다. 판단 기준은 segments.txt의 `segment 1 rc=0`이다.
- 동시에 떠 있는 동안 listen 포트를 세었다: GPU 0 블록 254, GPU 1 블록 254, T068(GPU 2) 블록 254. 블록 사이 겹침은 없고 segfault·gloo 오류도 없었다. 나머지 listen 포트는 OS가 port 0 bind로 준 것이라 충돌할 수 없다.
- 사용 전 `ss`가 없어 `/proc/net/tcp{,6}`로 17000–22999·29000–31999를 확인했다(사용 중 0개).
- smoke GPU-h 0.267(0.138 + 0.129).

## 분석 스크립트 검증
`t069_summary.py --check`를 t063-pi0-grpo-s0에 돌리면 step 27에서 0.750/0.750, Δonce +0.1406 [+0.0781, +0.2109], 20승 2패가 나온다. 이는 t063_paired.py 출력과 같다. 명세의 "[+0.070, +0.211]"은 EXPERIMENTS.md가 CI를 [+0.07, +0.21]로 반올림해 적은 값이고, 원래 값은 [+0.078, +0.211]이다.
- 출력: `/outputs/StochRL/t069/summary.json`, `summary_ko.md`
- 실행: `cd <worktree>/vla_residual && /workspace/data0/t058/venv/bin/python t069_summary.py --check`

## 예산
상한 17.5 GPU-h(`/outputs/StochRL/t069/BUDGET`). 추정은 PPO 3 × 3.45 + GRPO 2 × 3.2 + smoke 0.27 = 17.0이다(π0.5 PPO 3.30–3.45, π0 GRPO s0 2.90).

## 위치
- 로그: `/outputs/StochRL/t069/chain.log`, `offharness.log`(attempt별 GPU-h), `offrun_<id>.log`
- run: `/outputs/StochRL/runs/<id>`, ckpt: `/workspace/data0/t069/ckpt_runs/<id>`
