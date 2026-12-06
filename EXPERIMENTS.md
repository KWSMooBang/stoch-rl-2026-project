# StochRL — EXPERIMENTS

학습 run은 아직 없음. 아래는 평가·분석 task 결과 (GPU 0).

| task | 날짜 | 내용 | 결과 | 판단 | GPU-h |
|---|---|---|---|---|---|
| T001 | 2026-11-16 | UVA 환경·공식 ckpt 재현 | PushT 0.993 / PushT-M 0.856 / LIBERO-10 0.90 (mean score) | keep → 이후 UVA 중단 | 0.4 |
| T002 | 2026-11-16 | UVA PushT 물리 shift·위치 OOD pilot | 질량 ×5/10/20 성공률 0.54/0.16/0.10, 위치 OOD는 벽·모서리만 상상 붕괴 | 기록용 (UVA 중단) | 3.5 |
| T003 | 2026-11-16 | LeRobot 서브모듈 + Cosmos3 Edge 환경 | LIBERO-10 47/50 = 94.0% (문서 95.2%), chunk b1 0.93 s | keep | 0.7 |
| T004 | 2026-11-16 | LIBERO-Object instruction swap (Cosmos3-Edge-Policy-LIBERO) | swap 91–94%가 원래 물체 i, follow 2%. 같은 샘플 영상≠행동 0.3%. t=0 민감도 행동 1.08 / 영상 1.11 | 가설(영상은 shortcut 안 빠짐) 기각 | 2.8 |
| T005 | 2026-11-17 | base Cosmos3-Edge world model로 swap 영상 | 생성 실패(사람 판단) | discard, 중지 | ≈1 (중지) |
| T006 | 2026-11-17 | π0.5 handover PoC (oracle pre-grasp) | H0 follow 25.6% / H1 follow 55.6%, partial 39.2%, return 0% / C 100% | keep: shortcut은 위치, handover로 해결. 남은 실패는 place | 2.4 |
| T007 | 2026-11-17 | GraspGen + LIBERO point cloud lift | 원본 top-1 24.4% / 필터 top-k 87.2% / oracle top-down 98.9% | keep (필터 필수) | 0.5 |
| T008 | 2026-11-17 | residual RL PoC 첫 시도 (frozen π0.5 + SAC) | t008-A-R2-s0 0/20 (results.tsv final_success 0.0) | discard: 그리퍼 채널 D 결함 | ≈2.1 |
| T008b | 2026-11-17 | 그리퍼 분리(D_g=2) 후 재제출 | t008b-A-R2-s0 0/20, t008b-A-R3-s0 0/20 (hand-coded 상한 10/20, 20/20) | discard: 학습 설정 문제, 나머지 7 run 취소 | ≈1.8 |
| T008c | 2026-11-17 | 원인 디버그 + 40k 확인 학습 | c1 0/20(EE–j 5 cm) / c3 0/20 / c2b(RLPD 데모) 1/20, grasp j 50% | 원인 확인. 데모 없이 성공 0 | 1.75 |
| T009 | 2026-11-17 | 가상 손 trace 보상 Stage 0 (ManiSkill 3 state PPO, 1.0M step, seed 3) | PullCube: X3 0%, S3 81.8%, S5 53.0%, S1 82.9%, S6 0%; C0 σ10 87.1% vs S5n10 51.2%. PushCube: X3 0%, S5 81.5%, S1 82.0% | keep(부분 지지): 손 > 물체, RL < controller | ≈1.3 |

## T004 메모
- 영상과 행동은 같은 denoising에서 함께 샘플되므로 일치는 구조상 예상 가능. 남은 질문: 정책 미세조정 전 base world model(Cosmos3-Edge)의 영상은 instruction을 따르는가.
- 4 suite 체크포인트(LIBERO-Goal 포함)인데도 shortcut이 강함.
## T006 메모
- π0.5 H0 shortcut = "j가 자기 scene에서 놓이던 자리(A/B)"의 물체를 집음 (193/250). j가 그 자리면 follow 50/50, 아니면 7%. Cosmos3도 같은 분할에서 5/50 vs 0/200.
- 그리퍼를 j 앞에 두면 instruction이 i여도(H2) j를 집음 → 그 지점에서 언어는 대상을 정하지 않음.

## T008 메모
- 할인 PBRS(Φ(terminal)=0)는 에피소드 합이 정책과 무관하게 ≈ −Φ(s0)라 reach 신호를 주지 못했다. 성공 종료 step 순보상 +0.10 < shortcut 종료 +0.50.
- SAC α0=0.1은 step 보상(~0.01)보다 훨씬 커서 탐색 noise가 frozen π0.5를 망가뜨렸다. α0=1e-3, target entropy −4로 고치면 손이 j 근처(5 cm)까지 간다.
- 같은 조건에서 oracle goal hand-coded controller는 20/20. RL(최선 1/20)은 아직 단순 기하 controller보다 훨씬 낮다.

## T009 메모
- 물체 궤적만 쓰는 보상(X3, HuDOR 방식)은 두 과제 모두 1.0M step에서 0% — 접촉 전 신호가 없음. 단 X3는 정지에도 정답 보상의 54%를 받는 약점이 있다.
- 같은 trace를 따라가는 controller(C0)가 깨끗한 trace 100%, σ=10 mm 87–91%. RL(51–82%)은 어느 조건에서도 넘지 못함 — T008c와 같은 결론.
- S5(손+물체+접촉)가 PullCube에서 seed 1개씩 0%로 붕괴. 손 trace만(S3)이 더 안정.

## T010 (2026-11-18) attention 진단 P0 — keep
| T010 | 2026-11-18 | π0.5 action expert→image attention, LIBERO-Object swap | attention 1위: off-spot 80개 중 spot obj 55 / j 7, 행동 일치 77%, dissociation 3%. spot obj masking Δpos 0.29–0.40 | keep: attention은 위치 shortcut을 그대로 반영. P1 No-Go 권고, 사람 지시로 T011 진행 | ≈1.6 |

## T012 (2026-11-18) LIBERO-Goal 목적지 handover 진단 — keep
| T012 | 2026-11-18 | π0.5, LIBERO-Goal 새 조합 5개(goal15) handover·coverage | H-grasp 15/50(=base), **H-dest 50/50**, H-dest-wrong 학습 목적지 46/50, coverage best-of-16 29% vs 23% | keep: shortcut은 transport 방향, 목적지 waypoint로 해결, 후보 재선택 No-Go | ≈1.6 |

## T013 (2026-11-18) DA-CGC gridworld 관문 — No-Go
| T013 | 2026-11-18 | 8×8 gridworld goal-conditioned DQN, shortcut 재현 관문 | balanced B0 SR_seen 0.02, SER ≈0(held-out 실패는 전부 시간 초과), B6 seen 1.00/unseen 0.00 | 관문 No-Go: shortcut 재현 안 됨, 조합 일반화 실패 | 1.41 |

## T014 (2026-11-18) AAPR 2D pushing — 부분 지지
| T014 | 2026-11-18 | 2D 관성 pushing + SAC, 방법 10 × 바람 4 × seed 5 | ar1 AUC: aapr1 0.81, mh 0.75, M0 0.69, prog 0.65, aug 0.87 / ar1_hi SR: aapr1 0.64, M0 0.28, prog 0.20, aug 0.98 / bias·iid SR ≈1.00 | 부분 지지: one-step AAPR > progress·M0(지속 바람), 그러나 multi-horizon < one-step, 계산량 맞춘 aug가 전 조건 최고 | 1.91 |
| T013b | 2026-11-18 | 5×5 + FiLM + demo warm start로 관문 재시도 | balanced SR_seen 0.99(Go), SER ≤0.003(No-Go), held-out 실패 96–100% 시간 초과, B6 FiLM unseen 0.00 | 관문 No-Go: shortcut이 아니라 조합 일반화 실패 | 0.96 |

## ManiSkill rep-critic (2026-11-19~)
| T016 | 2026-11-19 | RLinf PutOnPlate25Main, frozen SFT π0.5 E01 + 후보 다양성·Oracle-N | success_once 53.3%, OraclePass@16 0.61 vs N=1 0.40, chunk 선택 순수 기여 +0.03 | keep: baseline 범위 Go, E06 약함 → E03·E04+E07 주 경로 | ≈2.5 |
| T017 | 2026-11-19 | E02 rollout 데이터 + 후보 라벨 + 다중 continuation Oracle | 500 ep, success_once 0.586, E[max p]−E[p] ≈ 0.12 [0.07,0.15](잡음 보정 0.035) | keep: 데이터 완성, E06 보조 유지 | ≈3.2 |
| T018 | 2026-11-19 | E03 표현 probing | 성공 AUC 0.894(vlm17), value R² 0.731, geo R² 0.943, raw 대비 +0.08–0.60; ae_cand 후보 ranking ≈ chance | keep: 가설1 지지, 가설2 부분 | 0 |
| T019 | 2026-11-19 | E04 critic (입력 9종 × BCE/Q/NCE) | 같은 상태 ranking 최선 0.544 = action-only 0.543, 상태 가치 AUROC VLA 0.81–0.85 vs Raw 0.60–0.68 | keep(부분): 가설1 상태 가치 수준, 가설2 약함, E07 No-Go | 0.95 |
| T020 | 2026-11-19 | E06 closed-loop reranking N=8, paired 150 ep | success_once B0 0.547, Random8 0.573, ActOnly8 0.613, Critic8 0.620; Critic8−ActOnly8 +0.007 [−0.087,+0.100] | discard(제어 가설): 이득 ≈ 상태 무관 action 규칙 | ≈1.5 |

## Value-to-Control (2026-11-19~)
| T021 | 2026-11-19 | RLinf 5개 알고리즘 smoke (PickCube MLP) | 5/5 통과, GRPO는 grouped env 필요 | keep(인프라) | ≈0.6 |
| T023 | 2026-11-19 | value audit | V̂ AUROC 0.90(같은 t 0.81), ECE 0.043, ΔΦ→성공 0.60 vs time 0.50, raw와는 비슷; low-V gate recall 0.94, ΔV gate No-Go; PBRS Φ_T=1로 성공 순보상 0.15→1.14 | B 조건부 Go, C(low-V) 조건부 Go | 0 |
| T027 | 2026-11-19 | E09 최종 정리(새 실험 없음) | Q1 부분, Q2 약함, Q3 기각(Critic8−ActOnly8 +0.007), Q4 부분·미완 | 보고서 /outputs/StochRL/t027/report_ko.md | 0 |
| T026 | 2026-11-19 | branch advantage mini (A안 축소: VLA 후보 vs xy perturbation) | noise 보정 gap VLA8 0.030 vs MIX8 0.013, Δexcess −0.017[−0.048,+0.006]; base보다 나은 pert 없음; pert 2.1 cm 이동에도 결과 일치 0.87 (회복 동작) | discard(A안): 병목=결과 잡음·회복, critic 학습 안 함 | 0.81 |
| T022 | 2026-11-19 | frozen π0.5 residual RL 5개 알고리즘 (held-out 128, B0 0.586/0.570) | once/end: GRPO 0.742/0.625 (Δonce +0.16[0.05,0.27]), PPO s0 0.688/0.508, s1 0.703/0.305 (Δonce +0.10, +0.12; end 하락), SAC 0.031/0.000, CrossQ 0.078/0.008, DAgger 0.031/0.008 (첫 평가부터 붕괴) | keep: GRPO·PPO(once 개선). off-policy 3개는 공통 버그 의심 → 무효, 진단 필요. 성공 후 end 하락 문제 | 7.54 |
| T022 정정 | 2026-12-03 | T057 감사: T022 SAC·CrossQ의 anchor(1.0·‖tanh μ‖²)가 Ray tracing 래핑 때문에 적용되지 않았다 | t022-sac-s0, t022-crossq-s0-r1은 anchor 없이 학습됨(vr_anchor 지표·마커 없음). 다른 실험의 patch는 영향 없음(/outputs/StochRL/t057/patch_audit_ko.md) | T022 off-policy 결과는 설정 결함으로 무효, 재학습은 T057 | 0 |
| T024 | 2026-11-20 | PPO residual + PBRS (Φ: VLA V̂ β0.3/1.0, raw β1.0, time β1.0; B0=t022-ppo-s0/s1) | aulc_once VLA 0.673/0.704, raw 0.703, time 0.684, β0 0.691/0.659; once 0.69–0.73(Δ+0.10~+0.14); end: vla-b03 0.695(+0.13[0.02,0.23]), 나머지 0.48–0.61 | discard(B 가속 가설): VLA Φ가 raw·time과 구별 안 됨. vla-b03 end는 T030에서 재현 확인 | 5.02 |
| T028 | 2026-11-20 | GRPO residual + VLA PBRS β0.3 (b10은 예산 가드 SKIP) | once/end 0.703/0.445, aulc 0.650 vs sparse GRPO(t022-grpo-s0) 0.742/0.625, aulc 0.715; Δend vs B0 −0.13[−0.24,−0.02] | discard: GRPO에선 shaping이 결정별 credit 없이 실패-only group 신호만 줌, 성능 하락 | 1.56 |
| T029 | 2026-11-20 | 성공 유지 보상 H1(r=h_t−h_{t−1}, 성공 종료 없음, return≡end) GRPO·PPO | PPO-hold once/end 0.711/0.641 (sparse PPO 0.688/0.508, 0.703/0.305), GRPO-hold 0.555/0.492 (sparse GRPO 0.742/0.625) | 부분 keep: PPO는 성공 후 end 하락 해결, GRPO는 학습 실패 (seed 1) | 2.97 |
| T030 | 2026-11-20 | seed 재현 (GRPO s1·s2, PPO+VLA β0.3 s1·s2, PPO β0 s2) | 3-seed 평균 once/end: GRPO 0.752/0.662 (once Δ+0.11~+0.23 전부 유의), PPO+VLA β0.3 0.724/0.583, PPO β0 0.698/0.451; vla-b03 end 개선은 s1·s2에서 재현 안 됨(vs B0 −0.04, −0.05) | keep: GRPO sparse가 최선. VLA shaping discard 유지 | 6.29 |
| T031 | 2026-11-20 | counterfactual P1 재설정 (one-shot 후보 + frozen π0.5 continuation, 33 상태 × 13 후보 × CRN 4) | 잡음 disc 0.068; E1 net −0.076[−0.24,+0.09], E3(3 chunk) +0.136[+0.05,+0.24]; 비특권 후보 net 전부 음수(T1 −0.19, GRIP −0.14, T05 −0.09, YAW −0.02) | No-Go(one-shot + μ=π_VLA). 반복 개입·μ=residual 정책만 가능성 | 0.57 |
| T032 | 2026-11-20 | residual 입력 E0(VLA feature 0) GRPO × 3 seed vs E2(기존 GRPO) | once 0.690 vs 0.752 (−0.06[−0.18,+0.05]); end 0.274 vs 0.662 (−0.39[−0.58,−0.18]); end preservation 0.28 vs 0.76; P(end 실패|once 성공) 0.62 vs 0.12 | VLA feature는 once(교정)에는 기여 미확인, 성공 뒤 유지(end)에 필수. 기전 미확인 | 3.91 |
| T034 | 2026-11-20 | 성공 후 residual 기전 (평가 전용 6 ckpt + GPU 0 B0) | 성공 뒤 수직 residual E0 −2.3 vs E2 +0.8 mm/step (−3.1[−4.5,−1.5]); 성공 상태 결정당 상실 E0 0.168 / E2 0.021 / B0 0.009; norm 차이는 CI 0 포함; GPU 0 B0 0.555/0.531 | 기전 지지: VLA feature 없으면 성공 뒤에도 residual이 물체를 아래로 눌러 망침(크기 아닌 방향) | 0.55 |
| T035 | 2026-11-21 | base-anchored GRPO (group 8 = base 2 + residual 6, A=(R−b)/σ_res) × 3 seed | once/end 평균 0.568/0.378 vs E2 0.752/0.662; end vs B0 −0.18~−0.21 (3/3 유의); advantage 양수 6–8%, 학습 중 성공 residual 0.20 vs base 0.55 | discard: 탐색 noise가 base를 망쳐 양수 신호 부족(POMO) | 3.97 |
| T036 | 2026-11-21 | competence-gated residual (V̂_end gate g=σ((τ−V̂)/T), G1 고정 ×3, G2 학습 ×2, 진단 평가) | G1 평균 0.615/0.568, G2 0.676/0.633 (gate 거의 안 학습) vs E2 0.752/0.662; 학습 중 성공 0.48 (E2 0.2); 진단: gate만 씌우면 once −0.01~−0.10 | discard: 탐색은 안전해지나 성공 전 수정 기회도 막힘 | 7.26 |
| T037 | 2026-11-21 | 최소 정보 residual (E0 + V̂_end 스칼라), seed 0만 | once/end 0.711/0.258 (end vs B0 −0.31[−0.42,−0.20]); E0 s0 0.758/0.477, E2 s0 0.742/0.625 | STOP(discard): V̂_end 1차원으로 성공 뒤 붕괴 회복 안 됨 | 1.45 |
| T038 | 2026-11-21 | committed residual (u·탐색 noise를 k=3 결정 유지), seed 0만 | once/end 0.609/0.430 (end vs B0 −0.14[−0.25,−0.04]) vs E2 s0 0.742/0.625 | STOP(discard): commit된 무작위 탐색이 base를 더 흔들고 학습 신호 감소 | 1.47 |
| T040 | 2026-11-21 | Q-VGM/Q-Flow 관문: chunk critic(IQL 10-head) 순위·gradient 정렬 + closed-loop Q-ascent + action expert 메모리 | 순위 0.634 vs action-only 0.548(+0.09[0.01,0.16], 큰 변화 쌍만); 정렬 차이 n.s.; Q-ascent α0.05 end −0.23[−0.33,−0.13] vs B0(critic hacking); action expert full 학습 peak 11.1 GB | 부분 → A/B 구현 안 함(No-Go 권고) | 0.92 |
| T039 | 2026-11-21 | noise 공간 조종 (π0.5 초기 noise z_ref+2·tanh(u), GRPO), seed 0만 | once/end 0.492/0.453 (B0 대비 −0.09/−0.12 유의), 학습할수록 하락 | STOP(discard) | 1.88 |
| T041 | 2026-11-22 | JitRL(arXiv 2601.18510) 1단계: kNN return 메모리 advantage의 같은 상태 후보 순위 (CPU) | J2 0.562 vs 상태 무시 대조군 0.560 (+0.003[−0.055,+0.062]), J1 0.515; 메모리 곡선 평평; T040 branch에서 chance | No-Go: 후보 분포 좁고 결과 잡음 큼 | 0 |
| T042 | 2026-11-28 | RL token(RLT, π0.5 frozen, 복원 학습) z_rl을 GRPO residual 입력으로 (VLM17 평균 대체), seed 0만 | once/end 0.633/0.484 vs E2 s0 0.742/0.625; probe에서도 z_rl < VLM17 평균(성공 AUROC 0.862 vs 0.914) | STOP(discard) | 2.16 |
| T043 | 2026-11-28 | 혼합형 P0: 특권 상태 결정 단위 WM(AR4, 앙상블) + 해석식 보상 + V_φ의 행동 gradient 정렬 (CPU) | 정렬 ρ WM 0.028[−0.05,0.11] vs critic(T040 repro) 0.110 vs oracle 1-step 0.165; WM grasp 구간 오차 = 선형 기준선 수준; 앙상블 불일치가 악용 못 잡음 | No-Go: 혼합형 P1 비권고 | 0 |
| T044 | 2026-11-28 | 시작 상태 은행 curriculum (T017 snapshot C1–C4, C0 50%) GRPO residual, seed 0만 | once/end 0.609/0.508 vs E2 s0 0.742/0.625; 은행 그룹은 학습 중 거의 항상 성공 → advantage 0 | STOP(discard) | 1.80 |
| T045 | 2026-11-29 | CRN-GRPO (그룹 안 π0.5 noise 공유) + 1단계 분산 분해 | 분해: CRN 효과 A−B ≈ 0 (init +0.013, E2 −0.025, CI∋0), 주성분은 residual 탐색(B−D 0.10–0.13), 탐색이 성공률 절반으로; 학습 s0 0.734/0.656, s1 0.680/0.430 (2 seed 평균 0.707/0.543 vs 같은 seed E2 0.781/0.692), s2 예산 SKIP | discard: CRN 분산 감소 없음. 병목은 residual 탐색 noise | 3.54 |
| T046 | 2026-11-29 | residual 탐색 noise 축소 (초기 log σ −1.5 → −2.0, 1단계 sweep으로 선택), seed 0만 | sweep: 정보 있는 그룹 비율 0.58 → 0.79, 학습 중 성공 0.16 → 0.25; 학습 s0 once/end 0.719/0.578 (학습 중 성공 0.44) vs E2 s0 0.742/0.625 | STOP(근소 미달): 학습 데이터 품질은 오르나 held-out 개선 없음 | 1.82 |
| T047 | 2026-11-29 | OOD 평가 (ID + Vision3/Semantic3/Execution2, B0·GRPO 3 seed·PPO s0 재학습·PPO-hold·E0) GPU 1 | once 범주 평균 B0→GRPO: Vision 0.461→0.587, Semantic 0.471→0.657, Execution 0.301→0.445; GRPO once 개선 7/8 env 유의, end 6/8; PPO는 4/8, 2/8; 상대 하락률은 B0와 비슷; E0는 OOD에서도 end 하락 | keep: 개선이 OOD에서도 가산적으로 유지, GRPO > PPO | 4.82 |
| T048 | 2026-11-29 | V̂_end를 progress 점수로 쓰는 GRPO (R = 1[성공] + 0.5·평균 p_t, 성공 뒤 p=1), seed 0만, GPU 1 | once/end 0.727/0.563 vs E2 s0 0.742/0.625; advantage 0 그룹 0 (sparse 0.21); 해킹 징후 없음 (실패 중 p>0.5 비율 0.07→0.08) | STOP(discard): 신호 밀도는 늘었으나 held-out 개선 없음 | 1.58 |
| T049 | 2026-11-29 | 실패 episode 점수 = max_t V̂_end (성공 1), 사람 제시 구조 그대로, seed 0만, GPU 1 | once/end 0.703/0.586 vs E2 s0 0.742/0.625, T048 0.727/0.563; 실패 max V̂ 중앙값 약 0.79 (80% 이상 > 0.5), 해킹 상승 없음 | STOP(근소 미달·무응답): 점수 간격이 좁아 실패끼리 순위가 신호를 지배 | ≈1.6 |
| T050 | 2026-11-30 | 보고서용 정식 run: residual GRPO·PPO 각 66 업데이트(≈0.29M env step) × seed 3, 마지막 ckpt 256 episode 평가, B0 재측정 256 (0.574/0.543) | final_256 once/end: GRPO s0 0.742/0.551, s1 0.723/0.559, s2 0.672/0.426 (평균 0.712/0.512); PPO s0 0.781/0.414, s1 0.684/0.402, s2 0.773/0.523 (평균 0.746/0.447); B0 대비 once GRPO +0.138[+0.047,+0.227], PPO +0.172[+0.076,+0.268]; end GRPO −0.031[−0.145,+0.077], PPO −0.096[−0.198,+0.016]; GRPO−PPO once −0.034[−0.116,+0.052], end +0.065[−0.049,+0.173]; 평균 곡선 end 정점은 둘 다 업데이트 22(≈100k) | keep(보고서 주 결과): 둘 다 once 유의 개선, 알고리즘 차이 n.s.; 긴 sparse 학습은 end를 해침(0.12M 대비 GRPO end −0.146[−0.271,−0.023]) | 19.71 |
| T051 | 2026-11-30 | T050 ppo-s2 final rep1 재평가(GPU 0 OOM 보충, GPU 1) + 3 seed 종합 표·그림 | ppo-s2 final_256 0.773/0.523; P(end 실패\|once 성공) GRPO 0.284, PPO 0.402, B0 0.054 (차이 −0.118[−0.235,+0.003]); preservation once ≈ noise 0.78, end 0.52/0.46 vs noise 0.71; recovery once 0.67/0.69 vs noise 0.34; 그림 /outputs/StochRL/t051 | keep: once 개선은 B0 실패 회복에서 오고, end 손실은 성공 뒤 무너짐 | 0.09 |
| T052 | 2026-11-30 | 특권 기하 진척도 p=[(1−tanh10d_tcp)+g+g(1−tanh10d_xy)]/3로 보상: GRPO 실패 점수 0.5·p(s_T), PPO PBRS β1 Φ_T=1, seed 0, 0.12M step | GRPO 0.742/0.578 (B0 대비 once +0.156[+0.06,+0.25], end +0.01 n.s.; advantage 0 그룹 0, 실패 점수 중앙값 0.03–0.04); PPO 0.781/0.633 (once +0.195[+0.10,+0.29], end +0.063 n.s.; sparse PPO s0 대비 짝지은 차이 once +0.094[0.000,+0.188], end +0.125[+0.016,+0.234]); 해킹 ≈0 | GRPO discard(V̂ 점수와 같은 결론: shaping 실패는 V̂ 품질 탓 아님); PPO 조건부 keep, seed 재현 대기 | 2.97 |
| T053 | 2026-12-02 | privileged 입력 진단: E2 GRPO 입력에 특권 8차원(tcp−물체, 물체−접시, grasp, 높이차) 추가, seed 0, GPU 2 | 0.719/0.617 (B0 대비 once +0.133[+0.04,+0.23], end +0.05 n.s.) vs E2 s0 0.742/0.625; 첫 층 가중치 변화 블록 모두 약 0.6%, oracle/VLA 비 1.007 | discard(사전 등록 ≤0.76): 0.75 천장은 표현 탓 아님. RL 신호·최적화 병목 | 1.50 |
| T056 | 2026-12-02 | AR(1) 시간상관 탐색 noise sweep(학습 전, ρ∈{0,0.5,0.8} × log σ∈{−1.5,−2.0}, 24 상태 × 8) | ρ>0은 같은 σ의 ρ=0보다 학습 중 성공 −0.04~−0.09, 정보 그룹 −0.08~−0.21, B0 실패 상태 발견 0; ρ=0은 T046과 192/192 일치 | STOP(사전 등록 GO 미충족): 무작위 방향의 연속 탐색은 base 궤적 붕괴를 키움 | 0.83 |
| T054 | 2026-12-02 | GRPO 조기 종료 제거 + 혼합 점수(0.5 once + 0.5 end + 0.5 hold 비율), seed 0 (mixcost 변형은 미실행) | 0.680/0.531 (B0 대비 once +0.094 n.s., end −0.04 n.s.) vs E2 s0 0.742/0.625; 점수가 모두 같은 그룹 0.21(E2 0.18); P(end 실패\|once 성공) 0.22(E2 0.16); 성공 뒤 z residual +0.24 mm/step | discard: 종료를 없애고 once 항을 남겨도 GRPO는 성공 유지를 배우지 못함(T029와 같은 방향) | 1.67 |
| T055 | 2026-12-02 | T052 PPO 거리 PBRS를 seed 1·2로 재현, GPU 2 | s1 0.781/0.641(같은 seed sparse 대비 end +0.336[+0.23,+0.45]), s2 0.719/0.508(차이 없음); 3 seed 평균 0.760/0.594 vs sparse PPO 0.698/0.451(once +0.062[−0.02,+0.14], end +0.143[−0.03,+0.33]), vs sparse GRPO 0.753/0.661(n.s.) | 부분 keep: PPO 평균 개선 방향이나 3 seed로 유의하지 않음, sparse GRPO 수준까지 따라옴; ④는 보류 | 2.62 |
| T058 | 2026-12-03 | RoboTwin adjust_bottle(+DR) π0.5 residual 준비·1차 학습(14차원 관절 residual, chunk 50, 4 결정/episode), GPU 0 | 1단계: base 0.500/0.484(clean 0.859, RLinf 85.94% 재현), residual 0 = base 16/16; 2단계 run 6개 모두 OOM(렌더러 VRAM 누적), -r2 첫 평가 0.664/0.648 | 준비 keep, 학습은 T059로 다시 | 3.61 |
| T059 | 2026-12-04 | RoboTwin 재학습: env 4 × 16 epoch, 3 업데이트마다 ckpt·재개, 9 업데이트마다 Ray 재시작; base 재측정(mb4) 0.492/0.469 | GRPO s0 0.719/0.711 (once +0.227[+0.15,+0.31] 31승 2패, end +0.242[+0.16,+0.32]); PPO s0 0.703/0.688 (once +0.211[+0.14,+0.29], end +0.219[+0.14,+0.31]); GRPO−PPO n.s.; P(end 실패\|once) 0.011/0.022 | keep: 다른 벤치마크·양팔 embodiment에서도 residual RL이 크게 개선(ManiSkill보다 큼), seed 1·과제 1 | 7.40 |
| T060 | 2026-12-05 | RoboTwin adjust_bottle π0.5 residual 보강: A3 clean 평가, A2 그룹 안 분산 분해, A1 GRPO seed 1·2, C1 탐색 폭 σ sweep(log σ −2.5/−0.5), GPU 0 | A3 clean: base 0.867, GRPO 0.891, PPO 0.898(n.s., RLinf VLA 전체 PPO 0.961); A2: ξ(π0.5) 효과 +0.002[−0.03,+0.03], ε(residual) 효과 +0.107[+0.05,+0.16], ε 없으면 결과가 모두 같은 그룹 94%; A1: GRPO 3 seed 0.721/0.714 (once +0.229[+0.15,+0.31], end +0.245[+0.16,+0.33]); C1: σ −2.5 0.633/0.609, −1.5 0.721/0.714, −0.5 0.695/0.695 | keep: RoboTwin 주 결과 3 seed 확정, 탐색 분산은 residual 가우시안에서 옴, 탐색 폭은 뒤집힌 U자 | 14.06 |
| T057 | 2026-12-05 | SAC 붕괴 진단·재학습: T022 anchor가 Ray tracing 래핑으로 미적용이었음 → 모델 쪽 anchor로 수정; σ 폭주는 entropy 항(사람 가설). sac(anchor+log σ 상한 −1.5) / sac-temp(anchor+α 1e-4) | sac 0.594/0.586(B0 대비 +0.008 n.s., |tanh μ| 약 0.007), sac-temp 0.555/0.555(n.s., log σ −2.0→−0.3, 학습 중 성공 0.28→0.05) | 붕괴는 해결, 학습은 안 됨: sparse 보상에서 Q가 평평해 anchor에 묶이거나 σ가 폭주. off-policy는 "붕괴 아니면 정체" | 3.18 |
| T061 | 2026-12-05 | OpenVLA-OFT base(결정적 argmax, 샘플링 noise 없음) RoboTwin residual GRPO: place_container_plate(log σ −1.5), handover_block(−2.5), env 2개, OOM 대책(3 업데이트마다 재시작) | place 0.719/0.383 vs base 0.625/0.438(once +0.094[+0.02,+0.17], end n.s.); handover once 0.289 vs 0.320(n.s., 학습 중 성공 약 0.20 정체) | 부분 keep: 결정적 base에서도 residual noise만으로 개선되는 과제가 있으나 효과는 작고, base가 약한 과제에서는 실패 | 9.73 |
| T064 | 2026-12-05 | residual 행동 분석(analysis): RoboTwin GRPO 3 seed·PPO, ManiSkill GRPO 3 seed 재평가 64 ep에 결정별 로깅(VR_DEC_LOG), 결정·차원·단계별 수정 크기, 경계·clip, 구제/손상 사례, GPU 0 | 평균 |tanh μ| RT 0.070–0.084, MS 0.059–0.064(최대 0.51, |s|>0.9 0%): α 경계는 수정을 자르지 않고 한계 clip은 그리퍼에서만(RT 41–53%, MS 50–82%). 수정은 앞쪽 결정·접근/잡기에 몰림(RT 결정 1–2 ≈0.09 → 4 ≈0.065, MS t=2–3 ≈0.085 → t≥9 ≈0.053). 구제 대부분이 base의 잡기 실패 수정(RT 10/12/9, MS 16/17/9건, 64 ep). 손상: RT 128 ep 구제 31–37 대 손상 2–3, MS 20–42 대 12–22(noise만 바꾼 B0 rep1도 21/20) | keep: 보고서 '무엇을 고치나' 절·한계 근거. 그림 /outputs/StochRL/t064/fig_* | 0.88 |
| T063 | 2026-12-06 | RoboTwin adjust_bottle(+DR) π0 SFT base로 residual 일반성 확인: 관문(base 재측정, residual 0 = base, smoke), init 분산 분해 A–D(16×8), GRPO s0 27 업데이트, GPU 0/4/5(4/5는 사람 승인 하네스 밖) | base π0 0.609/0.609(clean 64 0.9375) → GRPO 0.750/0.750, +0.141[+0.07,+0.21] 20승 2패(곡선 0.703→0.766→0.750); 분해: ε B−D 0.112[0.05,0.17](π0.5 0.107), ε 없을 때 ξ C−D 0.056[0.01,0.11](π0.5 0.008), C의 advantage 0 group 0.75 | keep: residual RL 개선이 π0에서도 재현. 탐색 분산 주 출처는 residual, 단 π0는 π0.5보다 덜 결정적 | 4.31 |
| T062 | 2026-12-06 | RoboTwin adjust_bottle(+DR) π0.5 보강 run: PPO seed 1·2, α ablation(×0.5, ×2, GRPO s0), σ sweep seed 1(log σ −2.5, −0.5), 27 업데이트, GPU 0/4/5(4/5 하네스 밖, 사람 승인) | PPO s1 0.758/0.758, s2 0.766/0.766 → PPO 3 seed 0.742/0.737(base 대비 once +0.250[+0.17,+0.33]), PPO−GRPO +0.021[−0.02,+0.07] n.s.; α×0.5 0.633(α×1 대비 −0.086[−0.15,−0.02]), α×2 0.672(−0.047 n.s., 학습 once 0.36); σ 2 seed: −2.5 0.648(−1.5 대비 −0.086[−0.14,−0.04]), −1.5 0.734, −0.5 0.715(−0.020 n.s., 학습 once 0.31) | keep: PPO≈GRPO 3 seed 확정; α는 ×1 최적(seed 1개); σ는 작을 때만 유의하게 손해, 클 때는 학습 중 성공률 손해 | 19.01 |
| T065 | 2026-12-07 | RoboTwin adjust_bottle(+DR) π0.5 GRPO·PPO 각 3 seed를 step 27 ckpt에서 54 업데이트까지 연장(평가 36/45/54), GPU 0/4/5 | 3 seed 평균 once 27→54: GRPO 0.721→0.724(54−27 +0.003[−0.03,+0.03]), PPO 0.742→0.750(+0.008[−0.03,+0.04]) 모두 n.s.; 54 vs base GRPO +0.232, PPO +0.258; P(end 실패\|once) GRPO 0.011→0.000, PPO 0.007→0.007; 학습 once 0.56–0.61 | keep: 약 27 업데이트에서 포화, 두 배 학습에도 오르지도 무너지지도 않음(ManiSkill 긴 학습 end 하락과 대비) | 19.20 |
