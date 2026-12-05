# T064 residual 행동 분석: 학습된 residual은 언제, 어디서, 얼마나 수정하는가

브랜치 `exp/residual-behavior` (`origin/exp/robotwin-ext`에서 분기). 코드 `vla_residual/t064_{eval,chain,analysis}.py|sh`,
로깅 훅 `rt_core.py` / `core.py`의 `VR_DEC_LOG=1` (eval split만, 행동은 바뀌지 않음). 통계 `t064_stats.json`, 그림은 이 폴더의
`fig_*.png` (200 dpi = 2×)와 `fig_*.pdf`. GPU는 **0.881 GPU-h, GPU 0만** 썼다 (`offharness.log`).

## 핵심 발견 3가지
1. **residual은 작고, 경계에 닿지 않는다.** 평균 |tanh μ|는 RoboTwin 0.070–0.084, ManiSkill 0.059–0.064다. 최댓값은 0.51 / 0.39이고,
   α 경계 근처(|tanh μ|>0.9)에 간 결정×차원은 **0%**다. 유계 α는 수정을 실제로 자르지 않는다. 자르는 것은 action/관절 한계 clip이고,
   이것은 **그리퍼에서만** 일어난다 (RoboTwin 활성 그리퍼 41–53%, ManiSkill 50–82%; 팔 관절·EE 위치·회전은 0%). base가 이미 0/1(±1)로 명령한
   그리퍼를 더 미는 수정은 무효가 된다.
2. **수정은 앞쪽 결정과 접근·잡기 단계에 몰린다. 구제의 대부분은 잡기 실패를 고친 것이다.** RoboTwin은 결정 1–2(≈0.09)가 결정 4(≈0.065)보다 크다.
   ManiSkill은 t=2–3에서 정점(≈0.085)을 찍고 t≥9에서 ≈0.053으로 내려간다. base 실패의 76–86%가 "물체를 한 번도 들지/잡지 못함"이다
   (RoboTwin 25/33, ManiSkill 25/29, 64 ep). residual 구제의 대부분이 바로 이 유형에서 나온다: RoboTwin GRPO 10/12/9, PPO 9건,
   ManiSkill GRPO 16/17/9건이 never-lifted/grasped → success다.
3. **손상(harm)의 크기는 환경의 결정성이 정한다. 수정 크기와는 거의 무관하다.** RoboTwin은 거의 결정적이다 (재평가 64/64 일치).
   128 ep에서 구제 30–37 대 손상 2–3이다. ManiSkill은 구제 20–42 대 손상 12–22인데, π0.5 noise만 바꾼 B0 (rep1 vs rep0)도 21/20을 뒤집는다.
   따라서 ManiSkill의 손상 수는 "작은 섭동 하나로 생기는 결과 뒤집힘" 수준이다. 손상 episode의 |tanh μ|(0.063–0.066)는
   변화 없는 episode(0.058–0.065)와 비슷하다.

## 대상과 방법
| 환경 | policy (ckpt) | 재평가 (로깅) | 기존 로그 (CPU) |
|---|---|---|---|
| RoboTwin adjust_bottle, π0.5 SFT, 14-D 관절 residual, 4 결정 × 50 action | GRPO s0/s1/s2 (t059/t060 step 27), PPO s0 (t059 step 27), base (residual 0) | held-out 첫 64 seed, DR rand (= 학습 중 eval 설정), noise rep 0 | 128 seed `eval_episodes.jsonl` (step-27 eval), base `/outputs/StochRL/t059/base` |
| ManiSkill PutOnPlate25 E2, π0.5, 7-D EE residual (Δpos 0.02, Δrot 0.1, grip 2.0), 16 결정 × 5 step | GRPO s0 (t022), s1/s2 (t030), step 27; B0 | held-out 첫 64 eid, noise rep 0 | 128 eid, B0 = `t050/b0/rep0`, noise 기준 = `rep1` |

- 재평가는 RLinf eval-only 경로(`final_eval.py`, 결정적 residual 평균)를 그대로 쓴다. 기존 eval과 비교하면 성공 여부가 RoboTwin 5개 run 모두 64/64,
  ManiSkill 60/63/61/64 일치한다 (PhysX 비결정성).
- 64 ep 로깅 성공률(success_at_end): RoboTwin base 0.484, GRPO 0.703/0.719/0.656, PPO 0.688. ManiSkill B0 0.547, GRPO 0.641/0.703/0.609.
- 결정 t에서 s = tanh(μ_t) ∈ [−1,1]은 α 대비 수정 비율이고, 물리 수정은 α·s다. RoboTwin 차원은 **병을 잡는 팔(활성, qpose_tag)**과
  **유휴 팔**로 다시 묶었다.
- 단계는 특권 상태로 나눈다. RoboTwin은 병 functional point와 활성 그리퍼 값을 ~10 물리 스텝마다 기록한다. 그 기준으로
  접근(병 안 들림·그리퍼 열림), 잡기(안 들림·그리퍼 닫힘), 운반(병 z > 초기+2 cm, 미성공), 놓기(check_success 참)이다. 결정의 수정은
  그 결정 안에서 각 단계에 머문 시간 비율로 나눠 준다 (residual은 chunk 안에서 일정하다). ManiSkill은 결정 경계 상태를 쓴다.
  접근(미파지·TCP–당근 ≥ 5 cm), 잡기(미파지·< 5 cm), 운반(파지·접시 xy 밖), 놓기(파지·접시 위, 또는 이미 성공)이다.

## 1. 결정별 수정 크기 (그림 i: `fig_i_decision_curve_{rt,ms}`)
| | t=1 | t=2 | t=3 | t=4 | 이후 |
|---|---|---|---|---|---|
| RoboTwin GRPO s0/s1/s2 (14-D 평균) | .076/.097/.085 | .090/.086/.091 | .058/.085/.070 | .056/.068/.068 | – |
| RoboTwin PPO s0 | .072 | .095 | .069 | .064 | – |
| ManiSkill GRPO 3 seed 평균 (7-D) | .065 | .082 | .086 | .071 | t≥9 ≈ .053–.058 |

- **성공 vs 실패 episode**: RoboTwin은 거의 같다 (GRPO 0.071/0.068, 0.085/0.080, 0.082/0.073; 성공 쪽이 조금 크다).
  ManiSkill은 앞쪽(t≤4)이 같고, **뒤쪽에서 실패 episode가 더 크다** (t≥8에서 ≈0.06–0.065 대 ≈0.053).
  성공 episode는 뒤쪽에서 들고 있기만 하면 되고, 실패 episode는 계속 수정한다.
- **상태 의존성**: 차원별 상수 offset이 E[s²]에서 차지하는 비율은 대부분 0.2 미만이다 (`offset_share_by_dim`).
  수정은 고정 bias가 아니고 상태마다 다르다. 결정별로 보면 첫 결정의 offset 비율이 높고 (RoboTwin 0.40–0.66, ManiSkill 0.22–0.55)
  뒤로 갈수록 내려간다. 초반 수정의 일부는 episode 사이에 방향이 같다. 예: RoboTwin 활성 j3·j4의 평균 부호는
  4개 run(GRPO 3, PPO 1)에서 모두 음수다 (j4 −0.05…−0.10, j3 −0.02…−0.04).

## 2. 차원별 (그림 ii: `fig_ii_dims_{rt,ms}`)
- **RoboTwin**: 활성 팔 j4(|s| 0.11–0.18, 0.025–0.040 rad)와 j3(0.09–0.17, 0.019–0.035 rad)가 가장 크다. j5·j6은 0.05–0.09다.
  유휴 팔도 0.04–0.13 수정한다. 물리량은 0.002–0.029 rad로 작지만, base가 유휴 팔을 거의 움직이지 않아 chunk 안 base 움직임 대비로는
  관절 0.8–2.9배다. 활성 팔 수정은 base chunk 움직임의 0.1–0.5배다. 활성 그리퍼 α는 0.5인데 물리 수정은 0.02–0.04다.
- **ManiSkill**: 7개 차원이 고르다 (0.05–0.08; z가 0.076으로 가장 크다). 물리량은 Δpos ≈1–2 mm/step, Δrot ≈4–8 mrad/step,
  grip ≈0.12–0.14다. base의 회전 명령이 거의 0이라서 roll·pitch 수정은 base 대비 3.5–13배다. 위치는 0.2–0.7배, 그리퍼는 0.12–0.15배다.
  "base가 거의 안 쓰는 회전 자유도를 조금 쓴다"는 해석이 가능하다.

## 3. 구제와 손상 (그림 iii: `fig_iii_{rescue,harm}_{rt,ms}`)
128 ep 기존 로그 기준 (success_at_end; 구제 = base 실패 → residual 성공):

| | 성공률 | 구제 | 손상 |
|---|---|---|---|
| RoboTwin base | 0.469 | – | – |
| RoboTwin GRPO s0/s1/s2 | 0.711/0.742/0.688 | 33/37/31 | 2/2/3 |
| RoboTwin PPO s0 | 0.688 | 30 | 2 |
| ManiSkill B0 rep0 | 0.539 | – | – |
| ManiSkill GRPO s0/s1/s2 | 0.625/0.758/0.602 | 33/42/20 | 22/14/12 |
| ManiSkill B0 rep1 (noise만 다름, 기준) | 0.547 | 21 | 20 |

64 ep 로그의 결과 전이 (`fail_modes`):
- RoboTwin base 실패 33 = never_lifted 25 + lifted_not_placed 7 + success_lost 1. GRPO가 never_lifted에서 success로 바꾼 것은 10/12/9건,
  lifted_not_placed에서 success는 3/3/3건이다 (PPO 9, 3). 손상은 4개 run을 합쳐 3건(64 ep)이다: success→success_lost 2 (s1, s2), success→never_lifted 1 (s2).
- ManiSkill base 실패 29 = never_grasped 25 + grasped_not_placed 3 + success_lost 1. GRPO가 never_grasped에서 success로 바꾼 것은 16/17/9건이다.
  손상은 대부분 success → never_grasped (7/6/1)이고, 그 밖에 → grasped_not_placed (3/1/3), → success_lost (1/2/3)이다.
- 구제 episode의 |s|는 변화 없는 episode보다 약간 크다 (RoboTwin 0.076 vs 0.069, 0.089 vs 0.082, 0.091 vs 0.075, PPO 0.082 vs 0.073).
- 사례 패널. 각 run의 사례 중 |s|가 가장 큰 것을 골랐다. 위 줄은 base, 아래 줄은 residual이고, 가운데는 차원×결정 |s|, 오른쪽은 특권 상태다.
  - RoboTwin 구제 (rt-g0, seed 100100042): base는 결정 2에서 그리퍼를 닫지만 병을 제대로 잡지 못하고 밀어서 병 자세만 바뀐다 (병 z 변화 없음). residual은 결정 1–2에서 활성 j2–j4를
    수정하고 (j4 |s|≈0.4), 같은 시점에 병을 잡아 z>0.9까지 올린다.
  - RoboTwin 손상 (rt-g1, seed 100100046): 둘 다 병을 든다. residual 쪽이 더 높이(≈0.99 m) 올렸다가 결정 4에서 병이 떨어져 z<0.9가 된다
    (success_lost). 큰 수정은 유휴 팔 j4다.
  - ManiSkill 구제 (ms-g0, eid 467203): base는 t≈2에서 당근에 4 cm까지 다가갔다가 놓치고 멀어진다. residual은 TCP–당근 ≈1 cm까지 붙어
    t=3–5에 잡고 접시로 옮긴다.
  - ManiSkill 손상 (ms-g0, eid 157720): base는 t=3에 잡아 t=5에 접시에 올린다. residual은 t=3에 TCP–당근이 ≈4–5 cm 남은 채 잡지 못하고
    당근을 밀어낸다. 이후 수정(yaw·z)은 회복하지 못한다.

## 4. 접촉 단계별 (그림 iv: `fig_iv_phases_{rt,ms}`)
| | 접근 | 잡기 | 운반 | 놓기 |
|---|---|---|---|---|
| RoboTwin GRPO 평균 |s| (시간 비율) | 0.086 (45%) | 0.079 (18%) | 0.070 (17%) | 0.064 (20%) |
| RoboTwin PPO | 0.080 | 0.075 | 0.070 | 0.067 |
| ManiSkill GRPO 평균 (결정 비율) | 0.068 (34%) | 0.082 (7%) | 0.070 (9%) | 0.054 (50%) |

- 두 환경 모두 접촉 전후(접근·잡기)의 수정이 가장 크고, 놓기·유지가 가장 작다. RoboTwin의 첫 결정에는 접근과 잡기가 섞여 있어 둘의 차이가 작다.
  ManiSkill의 "놓기"에는 성공 후 유지 결정이 포함된다 (시간의 절반).

## 5. clip 비율과 유계의 역할 (그림 v: `fig_v_bound_cdf`)
- |s|의 분위수: RoboTwin 중앙값 0.054–0.067, 90% 0.15–0.17, 99% 0.28–0.41, 최대 0.36–0.51. ManiSkill 중앙값 0.049–0.054,
  90% 0.12–0.13, 99% 0.20–0.22, 최대 0.28–0.39.
  **|s|>0.9는 0%**, |s|>0.5는 RoboTwin GRPO s1의 0.03%뿐이다.
- 한계 clip(실행 action ≠ base + α·s)은 결정×step 평균으로 RoboTwin 4.7–5.4%, ManiSkill 7.1–11.7%다. 전부 그리퍼에서 일어난다.
- 해석: 학습된 정책은 α의 약 5–10%만 쓰고, tanh가 포화되는 영역 근처에도 가지 않는다. "유계"의 역할은 실행 중 큰 수정을 잘라내는 것이 아니다.
  탐색과 초기화 단계에서 수정 크기의 척도를 정해 주는 것으로 보인다. 학습 끝의 μ는 이 범위 안쪽 깊숙이 있다.
  같은 성공률을 더 작은 α로 낼 수 있는지는 이 분석으로 답할 수 없다. alpha_scale 실험(T062)과 같이 읽어야 한다.

## 주의
- 로깅 재평가는 policy마다 64 ep다 (예산). 구제/손상 수는 128 ep 기존 로그 기준이고, 사례·차원·단계 분석은 64 ep 기준이다.
  사례 패널은 |s|가 가장 큰 사례라서 대표적인 크기보다 크다.
- ManiSkill policy는 명세대로 t022/t030(27 update) ckpt이고, T050(66 update) 최종 run이 아니다.
- RoboTwin 차원 이름 j1–j6은 aloha-agilex URDF 순서다. 해부학적 이름(어깨/팔꿈치)은 확인하지 않았다.
- 원래 계획은 L1 수정 지시에 따라 GPU 4·5도 쓰는 것이었다. GPU 4 제출이 이 세션의 권한 분류기에서 거부되어 GPU 0만 순차로 썼다.
  T063 gate1이 gpu0.lock을 잡은 동안(≈17분)은 기다렸다.
