# T070-pi05-u30 계획: RoboTwin adjust_bottle(+DR) π0.5 run 14개를 업데이트 30으로

- 지시(2026-12-11): 보고서의 RoboTwin 학습량을 27에서 30 업데이트로 통일한다. 이 task는 π0.5 run 14개를 맡는다.
- 브랜치 `exp/u30-pi05`. 1ac770b(`origin/exp/grpo-group-size`)에서 분기했다. 기존 스크립트는 고치지 않았고 t070 파일만 새로 만들었다.
- GPU는 **0과 1만** 쓴다(GPU 2는 T071, 4는 T072, 3은 금지). 포트 블록은 GPU 0 → 20000, GPU 1 → 17000이다.

## 파일 (vla_residual/)
| 파일 | 역할 |
|---|---|
| `run_t070.sh` | run_t065.sh 복사본. GPU guard {0,1}, TOTAL 30, ckpt `/workspace/data0/t070/ckpt`, Ray tmp `/workspace/data0/t070/r`, GRPO면 VR_GRPO_LOG=1(로그만 남김). `T070_EVAL_CKPT=<global_step_N>`이면 final_eval.py로 평가만 한다(update_rollout_weights + `self.evaluate()`, runner가 평가 step에서 부르는 것과 같은 호출) |
| `t070_offrun.sh` | 하네스 밖 실행(t069_offrun 방식): `gpu<G>.lock`과 `/queue/locks/<uuid>.lock`을 run 내내 잡고, lock 안에서 사용량 < 1000 MiB를 확인한다. runs/<id>/{STATUS,gpus,…}와 results.tsv 한 줄을 남긴다. train 모드는 원래 run의 step-27 디렉터리를 **복사**(cp -a, 원본은 읽기만)해 27 → 30을 이어 학습한다. 시도는 run당 최대 5회이고, 새 ckpt 없이 2회 연속 실패하면 멈춘다. 매 시도 전에 예산을 확인한다 |
| `t070_chain.sh` | 대기열 `/outputs/StochRL/t070/queue.txt` 하나를 GPU 0·1 worker가 순서대로 가져간다(A 6개 → B 8개). 예산을 넘는 run은 SKIP한다. 끝나면 chain.log 마지막 줄에 `chain done`을 쓴다 |
| `t070_metrics.py` | run별 metrics.json(t059_metrics, TOTAL=30) |
| `t070_summary.py` | L1이 체인 후 실행 → `/outputs/StochRL/t070/summary.json`, `summary_ko.md` |
| `t070_override_diff.py` | 원래 run 대비 overrides diff → `/outputs/StochRL/t070/override_diff.txt` |

## run (run_id, 출처 ckpt)
A. 평가만(T065가 27→54로 이어 학습하며 남긴 step 30 ckpt): `t070-pi05-{grpo,ppo}-s{0,1,2}-u30eval`
   ← `/workspace/data0/t065/ckpt/t065-<algo>-s<k>-u54/rlinf_logs/…/checkpoints/global_step_30`
B. 27 → 30 이어 학습 + 업데이트 30 평가: `t070-grpo-sig25-s0-u30`, `t070-grpo-sig25-s1-u30`, `t070-grpo-sig05-s0-u30`,
   `t070-grpo-sig05-s1-u30`, `t070-grpo-alpha05-s0-u30`, `t070-grpo-alpha2-s0-u30`, `t070-grpo-g4-s0-u30`, `t070-grpo-g16-s0-u30`
   ← 원래 run(t060/t062/t067)의 `global_step_27`

## 설정 동일성
- `override_diff.txt`(14 run 모두): 원래 run의 마지막 세그먼트 overrides와 다른 것은 component_placement GPU, logger path/experiment_name, resume_dir, max_epochs(27 → 30)뿐이다. **예상 밖 차이는 0건이다.** σ(`actor.model.vr_init.init_logstd`), α(`env.{train,eval}.vla_residual.alpha_scale`), G(`algorithm.group_size`, `env.train.vla_residual.seed_group`), seed(actor/env.train), `env.eval.seed=1000`은 모두 같다.
- 코드: 원래 run의 commit(2400bee, 218f9bd, af4bde9, 0ebc39a, c129209)과 1ac770b의 차이는 rlinf_ext의 포트 패치와 GRPO 로그, rt_core의 alpha_scale(기본 1.0이면 곱하지 않음)과 alpha 로그뿐이다. 학습·평가 계산은 바뀌지 않는다.
- 환경 변수 차이: VR_ALLOWED_GPUS / VR_PORT_RANGE(GPU·포트), VR_GRPO_LOG=1(σ·α run은 원래 없었다. 로그만 남기며 advantage 입출력은 그대로다).
- 평가: held-out 128 = `env.eval.seed=1000`, rt_core 평가 seed pool의 처음 128개, eval_noise_rep 0(학습 중 평가와 같은 VLA noise). 평가 seed는 RT_RESUME_STEP과 무관하다(rt_core: eval split이면 rs=0).
- 재개 절차: 원래 run도 9 업데이트마다 프로세스를 새로 띄워 ckpt에서 재개했다(RT_RESUME_STEP으로 학습 seed stream 재시드). 27 → 30은 같은 절차의 한 세그먼트이고, 마지막 step(30)에서 평가와 저장이 이루어진다(RLinf는 평가 후 저장).

## 검증 (smoke)
1. **평가 결정성·평가 코드 동일성**: T065 grpo-s0의 step 36 ckpt를 final_eval 경로로 두 번 평가했다(t070-smoke-eval36-a GPU 0, -b GPU 1). T065의 학습 중 업데이트 36 평가와 128 seed별로 비교했다.
   - a vs b: success_once 128/128 일치, success_at_end 128/128 일치(once/end 0.727/0.727)
   - a, b vs T065 학습 중 업데이트 36: once·end 모두 128/128 일치(T065도 0.727/0.727)
   - 모든 필드가 같은 것은 126/128이다. 나머지 2개는 res_abs가 최대 1.4e-2 다르다(GPU 부동소수 비결정성). 성공 결과는 같다.
   - 평가 1회 0.21–0.22 GPU-h(13분)
2. **이어 학습 1 업데이트**(t070-smoke-alpha2-u28, GPU 1, α×2, step 27 ckpt 복사 → 28, eval rollout_epoch 1): **rc 0**, 0.11 GPU-h(6.4분)
   - 업데이트 28 그룹: group_size 8, 그룹 8개, 각 그룹 8줄이 한 seed(확인함), resume_step 27. 점수 평균 0.625, 신호 그룹 8/8
   - advantage: 그룹 안 z-score(예: 3/8 성공 그룹 → +1.208 / −0.725, 5/8 → +0.725 / −1.208). 정상이다
   - alpha_train.json: alpha_scale 2.0(벡터가 기본값의 2배). ckpt global_step_28 저장됨
   - 피크 VRAM 16.9 GB(GPU 전체). T062 α×2 smoke 16.9 GB와 같다
   - rlinf_patch.diff는 원래 t062-grpo-alpha2-s0-r1과 바이트 단위로 같다. `No module named 'curobo'` traceback은 원래 run에도 있다(무해)
- smoke 합계 0.54 GPU-h(offharness.log)

## 예산
- 상한 8 GPU-h(`/outputs/StochRL/t070/BUDGET`, smoke 포함). 추정: smoke ≈ 0.7, A 6 × 0.25, B 8 × 0.55 → 합계 ≈ 6.6.
- 체인은 run 시작 전에 (기록된 GPU-h + 진행 중 run 추정 + 이번 추정) > 상한이면 SKIP한다. offrun은 매 시도 전에 확인한다.

## 요약 (L1 실행)
`CUDA_VISIBLE_DEVICES= /workspace/data0/t058/venv/bin/python -I vla_residual/t070_summary.py --check`
- 업데이트 27 재현 확인(현재 데이터로 통과): GRPO 3 seed once 0.7214, base 대비 +0.2292 [+0.148, +0.312], PPO 0.7422. T066과 같다.
- 통계: 다중 seed는 T066 방식의 2단계 bootstrap(seed 복원추출, episode는 replicate마다 한 번 뽑아 모든 run·base가 공유)을 쓴다. GRPO−PPO와 σ vs 기본은 seed 짝 단위로 뽑는다. 단일 seed(α, G)는 episode 짝 bootstrap이다.
- 신호 그룹: 업데이트 안에서 G개 연속 train 줄(한 seed)의 success_once가 모두 같지 않은 그룹의 비율이다.
- 상관: σ·α run 9개(π0.5)이며, T071의 π0 GRPO s0 업데이트 30 run(`t071*pi0*grpo*s0*u30*`)이 있으면 넣어 10개가 된다. `--pi0_run`으로 지정할 수 있다.
