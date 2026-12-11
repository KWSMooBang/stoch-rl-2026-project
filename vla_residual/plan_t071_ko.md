# T071 π0 RoboTwin adjust_bottle(+DR) GRPO·PPO 3 seed: 27 → 30 업데이트 이어 학습

사람 지시(2026-12-11): 보고서의 RoboTwin 학습량을 30 업데이트로 통일한다. 브랜치 `exp/u30-pi0` (origin/exp/pi0-seeds c0c976a에서 분기).

## run (GPU 2만, 한 번에 하나, 순서대로)
| run_id | 원래 run | 재개 ckpt (읽기만, 복사) | 설정 |
|---|---|---|---|
| t071-pi0-grpo-s0-u30 | t063-pi0-grpo-s0 | /workspace/data0/t063/ckpt_runs/t063-pi0-grpo-s0/…/global_step_27 | t063_grpo.yaml, seed 0 |
| t071-pi0-grpo-s1-u30 | t069-pi0-grpo-s1 | /workspace/data0/t069/ckpt_runs/t069-pi0-grpo-s1/…/global_step_27 | t063_grpo.yaml, seed 1 |
| t071-pi0-grpo-s2-u30 | t069-pi0-grpo-s2 | …/t069-pi0-grpo-s2/…/global_step_27 | t063_grpo.yaml, seed 2 |
| t071-pi0-ppo-s0-u30 | t069-pi0-ppo-s0 | …/t069-pi0-ppo-s0/…/global_step_27 | t069_ppo.yaml, seed 0 |
| t071-pi0-ppo-s1-u30 | t069-pi0-ppo-s1 | …/t069-pi0-ppo-s1/…/global_step_27 | t069_ppo.yaml, seed 1 |
| t071-pi0-ppo-s2-u30 | t069-pi0-ppo-s2 | …/t069-pi0-ppo-s2/…/global_step_27 | t069_ppo.yaml, seed 2 |

## 절차 (원래 run의 segment 재시작과 같음)
- `t071_offrun.sh`가 원래 `global_step_27`을 `/workspace/data0/t071/ckpt_runs/<id>/rlinf_logs/<id>/checkpoints/`로 `cp -a` 한 뒤
  **수정하지 않은** `run_t069.sh`를 `RUN_ID=<id> T059_CKPT_ROOT=/workspace/data0/t071/ckpt_runs T059_TOTAL=30 T059_RAY_ROOT=/workspace/data0/t071/r`로 부른다.
  → last_ckpt 27, `runner.resume_dir=…/global_step_27`, `RT_RESUME_STEP=27`(train seed 흐름 = 27에서 재개한 segment), `runner.max_epochs=30`.
- 업데이트 28–30 학습, 30에서 checkpoint, 평가는 train end(30)에서 held-out 128 (`env.eval.seed=1000`, rollout_epoch 32 × 4 env, 원래와 같은 seed·π0 noise).
  t059_train.py의 check_progress가 `step == max_steps`에서 평가한다(스모크에서 28에 평가 확인).
- metrics.json: `t071_metrics.py` (t059_metrics, TOTAL=30 → 평가 step을 30으로 표기). results.tsv 한 줄.

### overrides diff (원래 run 마지막 segment vs t071; 스모크 `t059_overrides_seg1.txt`로 확인)
```
- +cluster.component_placement={actor:0,env:0,rollout:0}          (t063-s0은 4)
+ +cluster.component_placement={actor:2,env:2,rollout:2}
- runner.logger.log_path=/workspace/data0/t069/ckpt_runs/<orig>/rlinf_logs
+ runner.logger.log_path=/workspace/data0/t071/ckpt_runs/<id>/rlinf_logs
- runner.logger.experiment_name=<orig>      + <id>
- runner.resume_dir=…/<orig>/…/global_step_18   + runner.resume_dir=…/t071/…/<id>/…/global_step_27
- runner.max_epochs=27                          + runner.max_epochs=30
```
algo, seed(actor.seed / env.train.seed), config 이름, env.eval.seed=1000은 동일. 설정 파일 t063_grpo.yaml은 t063 run의 코드(0001032)와 c0c976a 사이 변경 없음;
rlinf_ext.py 차이는 포트 범위 패치(_patch_port_range)뿐 (T069 run은 모두 c0c976a). 스모크만 `env.eval.rollout_epoch=1`, max_epochs 28.

## GPU·체인
- GPU 2만 (GPU 0·1 = T070, 4 = T072, 3 금지). 하네스 밖 실행: gpu2.lock + `/queue/locks/<uuid>.lock`을 run 전체 동안, 시작 전 < 1000 MiB, 포트 블록 29000–31999.
- `t071_chain.sh`: GRPO s0→s1→s2→PPO s0→s1→s2 순차. GPU가 바쁘면 10분마다 재확인. 로그 `/outputs/StochRL/t071/chain.log`, 마지막 줄 `chain done`.
- 재시도: run당 5회, 새 ckpt 없이 연속 2회 실패하면 정지 (run_t069.sh가 newest ckpt에서 재개). RUN_HOURS 2.
- 예산 상한 4.5 GPU-h (`/outputs/StochRL/t071/BUDGET`), 추정 0.6/run. 시작 전 (기록 GPU-h + 0.6) > 상한이면 SKIP.

## 스모크 (2026-12-11 17:04–17:11, GPU 2)
t069-pi0-ppo-s0 global_step_27 재개, 1 업데이트(27→28), 평가 4 episode:
- rc 0, segment `checkpoint 27 -> 28`, global_step_28 생성; train 64 episode resume_step 27 (once 0.609), eval 4 episode.
- value head 정상: `critic/value_loss=0.043` (T069 새 head 스모크 0.07–0.10보다 낮음 = 학습된 head가 복원됨).
- 피크 VRAM 17.6 GB (17571 MiB), Ray head 172.17.0.3:29000, VR_PORT_RANGE 30500–31999.
- 0.121 GPU-h (7.3분). `No module named 'curobo'` traceback은 T069 스모크에도 있는 무해한 RoboTwin import 경고.

## 요약
`vla_residual/t071_summary.py --check` (전 run 끝난 뒤): 원래 run(1–27, 평가 9/18/27) + u30 run(28–30, 평가 30)을 합쳐
업데이트 30 기준 GRPO·PPO 3 seed once·end, base 0.609/0.609 대비 짝지은 차이와 2단계 bootstrap CI, GRPO−PPO(같은 seed 짝, 2단계),
학습 중 성공률 1–30, GRPO 신호 그룹 비율 → `/outputs/StochRL/t071/summary.json`, `summary_ko.md`.
9/18/27은 t069_summary와 같은 난수 흐름(default_rng(1)), 30은 별도 default_rng(30).
재현 확인 (`--upto27`, 지금): GRPO 0.781 / PPO 0.797, step 9/18/27 표 전부와 train 1–27이 `/outputs/StochRL/t069/summary.json`과 동일.
