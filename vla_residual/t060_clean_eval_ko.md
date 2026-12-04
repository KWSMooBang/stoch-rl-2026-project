# T060 A3: clean 평가 (학습 없음)

브랜치 `exp/robotwin-ext`. 코드: `vla_residual/t060_clean_eval.sh`(RLinf + `final_eval.py`, run_t059.sh 경로), 분석 `vla_residual/t060_analyze.py clean`.
결과 JSON: `/outputs/StochRL/t060/clean/clean_eval.json`, seed별 결과: `clean/<target>/eval_episodes.jsonl`.

## 설정
- RoboTwin `demo_clean` = rt_core DR preset `clean`(배경·잡동사니·조명·책상 높이 랜덤화 없음, RLinf 평가 설정). train/eval env 모두 `dr=clean`이라 RTBatch 하나를 같이 쓰고 렌더러가 늘지 않는다.
- held-out 128 seed(RLinf eval_seeds 앞 128), eval seed 1000, π0.5 noise rep 0. T059 학습 중 eval과 seed·noise가 같고 DR만 다르다. 4 env × 32, π0.5 micro-batch 4, residual은 평균 행동(결정적)이다.
- 대상: base(residual 평균 0), `t059-adjust_bottle-grpo-s0` global_step_27, `t059-adjust_bottle-ppo-s0` global_step_27. **두 residual은 DR(rand)에서 학습했고 clean은 처음 본다.**

## 결과 (n = 128, base와 seed별로 짝지음, 95% CI는 seed bootstrap 10000회)
| 대상 | once | end | once − base | 승/패 |
|---|---|---|---|---|
| base | **0.867** (111/128) | 0.867 | — | — |
| GRPO s0 (27) | **0.891** | 0.891 | +0.023 [−0.031, +0.078] | 8/5 |
| PPO s0 (27) | **0.898** | 0.898 | +0.031 [−0.023, +0.086] | 9/5 |

- clean에서는 end가 once와 seed별로 모두 같다. P(end 실패 | once 성공) = 0(세 대상 모두).
- **검증**: clean base의 앞 64 seed는 T058 직접 경로 clean n64(0.859)와 **once 64/64, end 63/64가 seed별로 일치**한다(같은 64 seed에서 0.859 = 0.859). 128개 전체는 0.867이고 RLinf 공개 π0.5 SFT 85.94%와 맞는다.
- 비교: 같은 seed의 DR base는 0.492다(T059). DR에서는 GRPO가 +0.227, PPO가 +0.211이었다.

## 해석
- clean에서는 residual 개선이 작고 유의하지 않다(+2–3 pp, CI가 0을 포함). base가 이미 0.867이라 개선 여지는 실패 17개뿐이다. 두 정책 모두 그중 8–9개를 고쳤고 5개를 새로 실패시켰다.
- 해가 되지 않는다는 점이 중요하다. DR에서 학습한 residual(관측에 VLM 특징이 들어감)이 분포가 다른 clean 장면에서도 base를 망가뜨리지 않는다(−3 pp 이하는 CI 밖).
- RLinf VLA 전체 PPO는 clean에서 96.09%다. 우리 residual(0.89–0.90)은 clean에 맞춰 학습하지 않았으므로 직접 비교하는 수치는 아니다. 보고서에서는 "DR에서 학습한 싼 residual이 clean 성능을 유지하거나 약간 올린다"로 쓴다. RLinf 수치는 VLA 전체를 clean에서 미세조정한 상한 참고값이다.
- GPU-h: 0.130 + 0.128 + 0.129 = 0.39(하네스 밖, `offharness.log`)
