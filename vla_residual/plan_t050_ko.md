# T050 계획: 보고서용 residual GRPO·PPO 정식 run (각 300k step, seed 3)

- 브랜치 `exp/final-runs` (origin/exp/residual-seeds b60b623에서 분기), worktree `.claude/worktrees/final-runs`
- 사람 지시 2026-11-29 "각각 300k step 돌리자". 상한 18 GPU-h, GPU 0 또는 1만(GPU 3 금지).

## 1. 조건과 업데이트 수 산정
- 알고리즘 설정은 T022/E2 그대로다: `configs/t022_grpo.yaml`(group 8, critic 없음), `configs/t022_ppo.yaml`(GAE γ 0.96 λ 0.95, value head).
  관측·α·보상(첫 성공 +1 후 종료)·lr 1e-4·log σ −1.5·batch 256·업데이트당 1024 결정 slot(2 × 32 env × 16)이 모두 같다.
- 바뀌는 것은 override 세 개뿐이다: `runner.max_epochs=66`, `runner.val_check_interval=11`, `runner.save_interval=11`.
  - E2는 27 업데이트에 약 121k sim step을 썼다(t022/t030 6 run 119.0k–123.0k, 업데이트당 약 4.5k). 그래서 300k ÷ 4.5k ≈ 66 업데이트로 둔다.
  - 두 알고리즘의 업데이트 수가 같으므로 결정 slot 예산도 같다. 실제 env step은 성공 종료 때문에 달라지므로 `train_env_steps`로 기록한다.
  - RLinf 제약 `save_interval % val_check_interval == 0`: 11 % 11 = 0이므로 통과한다. 평가 시점(11, 22, …, 66)마다 checkpoint를 저장한다.
- config diff(`vla_residual/t050_config_diff.txt`): 기존 6 run(t022-grpo-s0, t030-grpo-s1/s2, t022-ppo-s0/s1, t030-ppo-s2)의
  `t022_overrides.txt`로 Hydra 전체 config를 compose해 T050 override와 비교했다.
  다른 줄은 위 세 개와 기록용 줄(log_path, experiment_name, GPU 배치 번호 0→1)뿐이다.
- seed: 0, 1, 2. 규칙은 T022/T030과 같다(run.sh가 `actor.seed = env.train.seed = seed`, `env.eval.seed=1000`).

## 2. 평가 설계
- 학습 중 평가: 11 업데이트마다 6번 한다. held-out 128 id, 결정적 행동, π0.5 noise 고정(rep 0)이라 B0와 paired이다.
- 최종 평가: **마지막 checkpoint(global_step_66)**로 128 id × noise rep 0, 1 = 256 episode를 잰다. 중간 최고점으로 고르지 않는다.
  - 도구 `vla_residual/final_eval.py`: `train_embodied_agent.py`를 그대로 실행하되 `EmbodiedRunner.run`만 "weight sync → RLinf evaluate 1회"로 바꾼다.
    checkpoint는 RLinf의 resume 경로(`runner.resume_dir`)로 읽는다. 따라서 학습 중 평가와 코드 경로가 같다.
  - `run_t050.sh`가 학습 직후 같은 harness job 안에서 rep 0과 rep 1을 차례로 돌린다(rep마다 약 330 s).
- B0 재측정: 같은 도구로 checkpoint 없이 잰다(zero-init 마지막 층 → residual 0). GPU 1, 4090, 256 episode. 결과는 `/outputs/StochRL/t050/b0/rep{0,1}`.
  - 결과: rep0 0.5625/0.539, rep1 0.586/0.547 → **256 episode B0 once/end = 0.574/0.543**.
    T022 val B0(GPU 1, rep0, 128)는 0.586/0.570이었다. 같은 id·noise인데 차이가 나는 것은 기존에 알려진 run 간 비결정성(T029·T047) 범위다.
  - 보고서 기준값은 이 재측정치다. 학습 중 곡선의 0점과 paired 차이도 B0 rep0로 다시 계산한다.
- metrics.json(`make_metrics_t050.py`)
  - eval_curve: 업데이트, once, end, env_steps, wall, B0 rep0 대비 paired 차이
  - final_256: once, end, rep별 값. B0 대비 paired 차이는 (eid, rep) 256쌍으로 계산하고, 95% CI는 eid 128개 cluster bootstrap으로 낸다.
    rep0을 같은 checkpoint의 학습 중 평가와 대조한 일치율도 넣는다.
  - aulc_once, aulc_end: B0 0점부터 update 66까지 env step 기준 사다리꼴로 구한다.
  - train_per_update: 학습 rollout 성공률, GRPO advantage 0 그룹 비율(8개 결과가 모두 같은 그룹), env step
  - train_env_steps, peak VRAM, 시간

## 3. 학습 전 검증 (모두 GPU 1에서 harness 밖에서 직접 실행)
1. **최종 평가 도구로 기존 checkpoint 재평가**: t022-grpo-s0 global_step_27을 rep0으로 평가했다.
   결과 **0.750/0.633**으로 기존 학습 중 0.742/0.625와 맞는다. episode별 일치율은 once 125/128, end 123/128이다(알려진 약 2% 비결정성).
2. **config diff**: 1절과 같다. 업데이트 수와 평가·저장 주기 외 학습 설정 차이는 없다.
3. **smoke(1 업데이트, seed 0, grpo·ppo)**: 학습 → 학습 중 평가 → checkpoint → 최종 평가(rep0) → metrics 전 과정이 rc=0이다.
   GRPO smoke에서 최종 rep0과 학습 중 평가의 일치율은 127/128이다.
   - 첫 업데이트 데이터 비교(`t050_first_update.py`, t022-grpo-s0 대비): episode id 순서(8 그룹)는 **완전히 같다**.
     그러나 그룹별 성공 결과는 다르다(10 vs 5 성공/64).
     원인: RLinf HF rollout worker는 샘플링 RNG를 seed하지 않는다. `actor.seed`는 minibatch shuffle generator에만 쓰인다.
     그래서 residual 탐색 noise는 같은 seed라도 run마다 다르다. T022/T030 run도 같은 성질이다.
     학습 코드를 바꾸지 않는 조건이므로 그대로 두며, seed는 "episode id 흐름 + shuffle"을 고정하는 것으로 해석한다.
     loss 등 첫 업데이트 scalar는 같은 크기 범위다(approx_kl 0.014 vs 0.013, grad_norm 4.4 vs 3.2).
   - PPO smoke: rc=0이다. value head checkpoint도 최종 평가에서 로드된다. 최종 rep0과 학습 중 평가의 일치율은 125/128이다.
     첫 업데이트(t022-ppo-s0 대비)도 eid는 같고 성공은 12 vs 14/64이다. scalar는 거의 같다: value_loss 0.0326 vs 0.0333, grad_norm 9.88 vs 9.72, policy_loss −0.32 vs −0.35.

## 4. 제출과 예산
- 순서: grpo-s0 → ppo-s0 → grpo-s1 → ppo-s1 → grpo-s2 → ppo-s2. chain은 `vla_residual/submit_t050.sh`다.
  - GPU 0 또는 1이 비었을 때만 제출한다(harness는 가장 낮은 번호의 빈 GPU를 준다).
  - `run_t050.sh`는 0/1이 아닌 GPU를 거부하며(exit 3), 거부되면 `-rN`으로 재제출한다.
  - 두 GPU가 모두 비면 동시에 2개까지 돌린다(smoke peak VRAM 약 17 GB).
- run당 비용 추정(smoke와 T022 시간 기준): 업데이트 약 135 s × 66 + 학습 중 평가 약 270 s × 6 + 최종 평가 330 s × 2 + 기동
  ≈ 11.3k s ≈ **3.15 GPU-h**. 명세 추정 2.8보다 크다.
- 사전 사용(검증·B0·smoke, GPU 1에서 22:20–23:09)은 약 0.82 GPU-h다. 6 run이면 약 19.7 GPU-h로 **상한 18을 넘는다.**
  - chain 예산 규칙: 제출 시점에 `사용(results.tsv t050-*) + 0.85 + 실행 중 run 수 × 3.2 + 3.2 > 상한`이면 SKIP한다.
    순서가 고정이므로 **ppo-s2가 SKIP될 가능성이 높다**(명세 규칙대로).
  - 상한을 올리면 chain 재시작 없이 `/outputs/StochRL/t050/BUDGET` 파일에 숫자를 쓰면 된다(예: 20).
- 기록: `/outputs/StochRL/t050/chain.log`, SKIP은 `/outputs/StochRL/t050/SKIPPED`
