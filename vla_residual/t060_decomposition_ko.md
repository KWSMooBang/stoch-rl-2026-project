# T060 A2: GRPO group 안 결과 분산 분해 (RoboTwin adjust_bottle + DR, 학습 없음)

브랜치 `exp/robotwin-ext`. 도구 `vla_residual/t060_decomp.py`, 분석 `vla_residual/t060_analyze.py decomp`(T045 analyze_t045 방식).
결과: `/outputs/StochRL/t060/decomp/decomposition.json`, episode별 결과는 `decomp/<policy>/episodes.jsonl`.

## 방법
- **ξ(π0.5 flow noise) 제어**: RLinf openpi `PI0Pytorch.sample_actions`는 x₁ = `noise`([50, 32])에서 Euler 5 step으로 flow ODE를 적분한다. SDE 항이 없고 `preprocess_observation(train=False)`라 augmentation도 없다. 그래서 관측이 정해지면 chunk는 ξ의 결정적 함수다.
  - 제어 지점은 `FrozenPi05.act(obs, noise)`의 `noise` 인자다. 도구가 `ResidualRoboTwinEnv._noise`를 바꿔 끼운다.
  - 공유: (상태, 결정 번호)마다 텐서 하나를 group 8명 모두에 준다.
  - 독립: (상태, 결정 번호, slot)마다 다른 텐서를 준다.
- **ε(residual 탐색 noise)**: u = μ + σ·ε, ε ~ (상태, slot, 결정)마다 고정. A와 B가 같은 ε를 쓴다. 끔 = u = μ.
- 조건: A ξ 독립 + ε 켬(= 학습 rollout), B ξ 공유 + ε 켬, C ξ 독립 + ε 끔, D ξ 공유 + ε 끔. D2 = 상태 4개에서 D를 다시 돌린 것이다.
- RLinf env 클래스를 그대로 쓴다(train split, 성공하면 종료, DR rand, 4 env). group 8 = 같은 train seed로 4 env를 2번 reset한 것이다(T059 학습과 같다).
- 상태: train seed 16개 × group 8 × 조건 4(+ D2 4개). 결과 = success_once(GRPO 보상)
- s² = group 안 불편분산. CI는 상태 bootstrap 2000회(조건끼리 짝지음)다.
- 정책 (i) init: μ = 0, log σ −1.5(= base + 탐색 noise, GRPO 시작점). (ii) t059 GRPO s0 step 27: log σ −1.49 ~ −1.51(학습 중 거의 그대로).

## 결과 (상태 16개, 괄호는 95% CI)
| 정책 | 조건 | 성공률 | 평균 s² | advantage 0 group(모두 0 / 모두 1) |
|---|---|---|---|---|
| init | A ξ독립+ε | 0.328 | 0.109 [0.057, 0.163] | 0.44 (0.38 / 0.06) |
| init | B ξ공유+ε | 0.359 | 0.107 [0.051, 0.163] | 0.50 (0.38 / 0.12) |
| init | C ξ독립 | 0.492 | 0.008 [0, 0.023] | 0.94 (0.50 / 0.44) |
| init | D ξ공유 | 0.500 | **0** | 1.00 (0.50 / 0.50) |
| GRPO 27 | A | 0.609 | 0.058 [0.016, 0.108] | 0.69 (0.31 / 0.38) |
| GRPO 27 | B | 0.617 | 0.066 [0.023, 0.115] | 0.62 (0.25 / 0.38) |
| GRPO 27 | C | 0.734 | 0.013 [0, 0.040] | 0.94 (0.25 / 0.69) |
| GRPO 27 | D | 0.688 | **0** | 1.00 (0.31 / 0.69) |

| 성분(s²) | init | GRPO 27 |
|---|---|---|
| ξ 효과 A − B | +0.002 [−0.025, +0.027] | −0.008 [−0.039, +0.016] |
| ε 효과 B − D | **+0.107 [+0.051, +0.163]** | **+0.066 [+0.023, +0.115]** |
| 물리·렌더러 D | 0 [0, 0] | 0 [0, 0] |
| ε 없을 때 ξ 효과 C − D | +0.008 [0, +0.023] | +0.013 [0, +0.040] |

- **결정성 검증**: D에서 group 8명의 결정별 base chunk 서명과 결과가 16/16 상태 모두 같다. D2 반복은 32/32 episode에서 chunk 서명(결정 4개 모두)과 결과가 D와 일치한다. RoboTwin + π0.5 경로는 같은 입력에서 비트 단위로 결정적이다.

## 해석 (framing과의 관계)
- **frozen π0.5의 flow noise는 결과를 거의 바꾸지 않는다.** ε가 없으면(C) 상태 16개 중 15개 group이 8명 모두 같은 결과를 내고 s²는 0.008–0.013이다. ξ를 공유하든 독립으로 두든(A vs B) 차이가 없다.
  - 그래서 base 정책을 그대로 GRPO에 넣으면 group의 94%가 advantage 0이다. 신호가 거의 없다.
- **탐색 분산은 거의 전부 residual 가우시안에서 온다.** init에서 ε를 켜면 s²가 0.008에서 0.107로 오르고(Bernoulli 상한 p(1−p)와 같다), advantage 0 group이 0.94에서 0.44로 준다.
  - 이 noise는 log-likelihood를 닫힌 형태로 계산할 수 있으므로 PPO/GRPO의 ratio에 그대로 들어간다.
  - framing "유계 가우시안 residual이 likelihood를 계산할 수 있는 싼 탐색층이 되어 PPO와 GRPO를 가능하게 한다"를 직접 지지하는 측정이다.
- 대가: init 탐색 noise(log σ −1.5)는 성공률을 0.49 → 0.33으로 낮춘다(ManiSkill T046과 같은 방향). 학습 뒤(GRPO 27)에는 ε 켬 0.61, ε 끔 0.73이다.
  - 학습 뒤 group의 69%가 advantage 0이다(모두 1이 38%). 신호가 줄어드는 것이 GRPO가 27 업데이트 근처에서 평탄해지는 이유 중 하나로 보인다(추정).
- ManiSkill(T045)과의 차이: ManiSkill에서는 ε 끔일 때 ξ 효과가 C−D ≈ 0.15였다. π0.5 noise가 결과를 실제로 흔들었다. RoboTwin π0.5 SFT에서는 그 값이 0.01이다. 이 base는 사실상 결정적인 정책이다.
  - 또 ManiSkill D는 렌더러 slot 차이로 0.03이었고 RoboTwin D는 정확히 0이다.
- 한계: 상태 16개, 과제 1개, ckpt 1개(seed 0)다. s² CI가 넓다(특히 GRPO 27).
- GPU-h: smoke 0.04 + init 0.78 + GRPO 27 0.75 = 1.57(하네스 밖)
