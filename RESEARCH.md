# StochRL — RESEARCH

## 폐기 (2026-11-19, 사람 결정): DA-CGC(T013/T013b), AAPR(T014). 요약은 /outputs/StochRL/t013, t014. (worktree·브랜치 삭제 여부는 확인 대기)

## Value-to-Control (2026-11-19, 사람 설계서 A·B·C)
순서: T023 value audit(CPU) → T022 residual 알고리즘 비교 → T024 B(VLA value PBRS, 성공 종료 Φ=1로 수정) → T025 C(value gate ablation) → A 축소판 T026(perturbation 후보 oracle gap, T022와 병렬, GPU 1).
T024 예산 5.5 GPU-h 승인 (2026-11-19 사람, GPU 0만). T022 사용 7.54 GPU-h(run 합). T026 0.81.
T028(GRPO + VLA potential shaping) 예산 2.8 GPU-h 승인 (2026-11-20 사람, GPU 0만).
T029(성공 유지 보상, GRPO·PPO 2 run) 상한 3 GPU-h, T030(seed 재현 5 run) 상한 6.5 GPU-h — 사람 지시 "T028 끝나면 진행" (2026-11-20, GPU 0만, T028 → T029 → T030 순).
T031 counterfactual P1(범위 재설정: 양성 대조군 E1/E3, 큰 후보, V̂ 낮은 상태, 잡음 기준선) 상한 0.6 GPU-h — 사람 지시 (2026-11-20, **GPU 1**). P2 이후는 P1 판정 뒤 결정.
T032 residual 입력 E0(VLA feature 0) GRPO × 3 seed, 상한 4.0 GPU-h — 사람 지시 "시작" (2026-11-20, GPU 0). E2 = 기존 GRPO 3 seed. CCFR은 E0/E2 차이 확인 뒤.
T034 성공 후 residual 기전 확인(평가 전용, 6 ckpt + GPU 0 B0 재측정) 상한 0.6 GPU-h — 사람 지시 "진행해봐" (2026-11-20, GPU 0).
아이디어 1·2 (2026-11-21 사람 지시: 선행연구 조사 후 순차). 조사 /outputs/StochRL/lit/ideas12_prior_work.md (아이디어 2는 FIND arXiv 2609.32069와 가장 가까움: critic gate vs 우리 V̂ gate). T035 base-anchored GRPO 상한 4.2 → T036 competence-gated residual 상한 8.0, GPU 0 순차.
후속 아이디어 (2026-11-21 사람 지시 "진행, 각각 첫 run이 안 좋으면 폐기하고 다음"): T037 최소 정보(E0+V̂_end) 상한 4.2 → T038 committed residual k=3 상한 4.5 → T039 noise-space steering 상한 5.0. 각 s0 사전 등록 기준으로 L1이 GO/STOP 파일로 판정. GPU 0 순차.
T040 Q-VGM/Q-Flow 관문(critic 행동 순위·gradient 정렬 + closed-loop Q-ascent + action expert 학습 메모리) 상한 1.0 GPU-h — 사람 지시 (2026-11-21, GPU 1). Go일 때만 Experiment A/B 구현.
T041 JitRL(arXiv 2601.18510) 1단계: kNN return 메모리 advantage의 같은 상태 후보 순위, CPU 오프라인만 — 사람 지시 (2026-11-22). closed-loop 2단계는 판정 후 사람 결정.
T042 RL token(RLT) residual 입력: π0.5 frozen, RLT encoder/decoder만 T017 관측으로 복원 학습 → GRPO residual 관측의 VLM17 평균을 z_rl로 교체. 상한 5.5 GPU-h, GPU 0, seed-0 GO/STOP — 사람 지시 (2026-11-28).
T043 혼합형(GRPO + world model BPTT 보조항) P0 관문: T017 특권 상태 결정 단위 WM + 해석식 보상 + V_φ의 행동 gradient 정렬을 T026/T031/T017 branch로 검증, CPU — 사람 지시 "한 번 진행해봐" (2026-11-28). Go일 때만 P1(GPU 0 run).
T044 시작 상태 은행 curriculum(T017 train snapshot, C0 50% + C1–C4 각 12.5%, 그룹 단위 같은 snapshot) GRPO residual, 상한 4.5 GPU-h, GPU 0, seed-0 GO/STOP — 사람 지시 (2026-11-28).
선행연구(2026-11-28): frozen VLA + residual + GRPO 조합은 검색 범위에서 없음. 가장 가까운 것은 ReCoVLA(arXiv 2606.09630, frozen π0.5 + VLA latent residual + PPO)와 Foresight Residual RL(arXiv 2607.16506, PPO). 정리 /outputs/StochRL/lit/residual_grpo_prior_work.md
T045 CRN-GRPO(그룹 안 π0.5 noise 공유) — 1단계 분산 분해 사전 측정 + 2단계 학습(seed-0 GO/STOP), 상한 4.8 GPU-h, GPU 0 — 사람 지시 (2026-11-28).
T046 residual 탐색 noise 축소: 1단계 초기 log σ sweep(S15/S20/S25/G30/S20G30, 정보 있는 그룹 비율로 선택) → 2단계 GRPO 학습 seed-0 GO/STOP, 상한 5.0 GPU-h, GPU 0 — 사람 지시 (2026-11-29).
T047 OOD 변형 평가(B0, PPO s0 재학습, PPO-hold s0, GRPO 3 seed × ID + Vision3/Semantic3/Execution2), 상한 5.0 GPU-h, **GPU 1** — 사람 지시 (2026-11-29). PPO sparse checkpoint는 11-23 정리로 삭제돼 재학습.
T048 V̂_end 자체를 progress 점수로 쓰는 GRPO(R = 1[성공] + 0.5·평균 p_t, 성공 뒤 p=1), 상한 4.5 GPU-h, GPU 1(11-29 사람 지시로 0→1), seed-0 GO/STOP — 사람 지시 (2026-11-29). 학습량 3배 GRPO는 보류.
T049 실패 episode 점수 = max_t V̂_end (성공 1), 사람 제시 구조 그대로(계수·평활화 없음), 상한 4.5 GPU-h, GPU 0 또는 1, seed-0 GO/STOP — 사람 지시 (2026-11-29).
T050 보고서용 정식 run: residual GRPO·PPO 각 300k step(66 업데이트) × seed 3, 11 업데이트마다 평가 + 최종 256 episode, B0 재측정. 상한 18 GPU-h, GPU 0 또는 1 — 사람 지시 "각각 300k step 돌리자" (2026-11-29; seed 3개는 L1 가정). 상한 20.5로 상향 — 사람 "상한 올려" (run당 3.15 GPU-h).
T050·T051 결과(2026-11-30): 0.29M step 마지막 ckpt에서 GRPO 0.712/0.512, PPO 0.746/0.447, B0 0.574/0.543. once는 둘 다 유의하게 개선되고 알고리즘 차이는 n.s.다. 긴 sparse 학습은 end를 해친다(평균 end 정점 약 100k step). 보고서 주 결과로 쓴다. 표·그림은 /outputs/StochRL/t051. 합 19.80 GPU-h.
T052 거리 진척 보상: 특권 상태 기하 진척도 p=[(1−tanh 10d_tcp)+g+g(1−tanh 10d_xy)]/3. GRPO 실패 점수 0.5·p(s_T), PPO PBRS β1 Φ_T=1. seed 0, 27 업데이트씩, GPU 0/1, 상한 3.2 GPU-h — 사람 "진행해줘" (2026-11-30; PPO 포함은 L1 판단).
UNITAS(WAM) flow 일치 보상 residual RL(VLABench) 아이디어는 사람 지시로 별도 세션(lab_UNITAS-RL, 세션 이름 unitas-rl-21)으로 넘김(2026-12-01). StochRL 교훈·P0 관문 제안을 전달함. 이 연구의 범위가 아니다. → 2026-12-04 사람: UNITAS 작업 전부 폐기. GPU 1은 더 이상 UNITAS 전용이 아니다.
외부 아이디어 검토 후 사람 지시 "2번 GPU에서 추천 순서대로 실험해봐"(2026-12-01): T053 oracle 입력 GRPO s0 → T054 GRPO 혼합 점수(조기 종료 없음, 0.5 once + 0.5 end + 0.5 hold, ± 제어 비용) s0 2개 → T055 PPO 거리 PBRS s1·s2 → T056 OU 시간상관 탐색 sweep(학습 전, GO 시 학습). GPU 2에서 하나씩 차례로(하네스가 주면 0·1 허용, 3 이상 금지). 합계 약 8 GPU-h. ④(그룹 정규화 step advantage)는 T055 재현 뒤. ⑤(dynamic sampling)는 T044·T048·T052 근거로 하지 않음. T054 상한 3.5로 상향 — 사람 "상한 올려" (2026-12-02).
T053–T056 결과(2026-12-02): ③ oracle 입력 0.719/0.617(표현 병목 아님) · ① GRPO 혼합 점수 0.680/0.531(discard) · ② AR(1) 탐색 sweep STOP · PPO 거리 PBRS 3 seed 0.760/0.594(sparse PPO 0.698/0.451 대비 개선 방향이나 n.s., sparse GRPO 0.753/0.661 수준). 결론: 0.75 천장의 원인은 표현·탐색 noise 구조·종료 규칙이 아니고 sparse RL 신호/최적화. ④·⑤ 보류. T054 mixcost 미실행(사람 판단 대기, L1 추천 생략).
T057 SAC 붕괴 원인 진단(temperature 가설 + 공통 off-policy 경로 + DAgger 라벨) 뒤 재학습, GPU 2(T058이 GPU 0을 예약하기 전에는 0도 허용), 상한 3.6. T058 RoboTwin π0.5 residual PPO·GRPO, GPU 0, 1단계(설치·base·이식 검증·비용) 상한 2.0 뒤 L1/사람 GO — 사람 지시 2026-12-03. T058 2단계 GO(GRPO+PPO 27 업데이트, 상한 6.8), T057은 UNITAS가 쓰지 않을 때 GPU 1 사용 허용 — 사람 승인 2026-12-03. T058 상한 7.3으로 상향, T054 mixcost 생략 — 사람 2026-12-03.
T058 2단계 run 6개 모두 GPU 0 OOM으로 실패(2.76 GPU-h, -r2 첫 평가 0.664/0.648 vs base 0.500/0.484) → T059로 GPU 0 하나에서 OOM 대책(env 6, expandable_segments, 3 업데이트마다 ckpt·재개) 뒤 GRPO+PPO 재학습, 상한 8.0(T058 합계 약 11.5) — 사람 선택 2026-12-03.
보고서 framing(유계 가우시안 residual = flow-matching VLA 위의 likelihood 계산 가능한 싼 탐색층) 보강 실험(2026-12-04 사람 선택): T060 RoboTwin π0.5 — A3 clean 평가, A2 분산 분해, A1 GRPO seed 1·2, C1 σ sweep(GO 뒤), 상한 14.0; T061 OpenVLA-OFT base place_container_plate·handover_block — 이식 관문 2.5 후 GO; T057 SAC(사람 승인 대기). RoboTwin은 GPU 0만, gpu0.lock으로 T060·T061을 차례로. T061 2단계 GO(place_container_plate σ−1.5, handover_block σ−2.5, 상한 8.5) — 사람 2026-12-04. T061 상한 9.5로 상향(handover_block 진행) — 사람 2026-12-05.
추가 실험(2026-12-05 사람 선택, GPU 0만): T062 RoboTwin π0.5 PPO seed 1·2, α ablation(×0.5, ×2), σ sweep seed 1(−2.5, −0.5), 상한 19.5(P2·P3는 GO_P2 뒤); T063 π0 base RoboTwin GRPO s0 + 분산 분해, 상한 5.0; T064 residual 행동 분석(CPU 위주, GPU 1.0 이하).
학습 연장(2026-12-06 사람 선택): T065 RoboTwin π0.5 GRPO·PPO 각 3 seed를 step 27 ckpt에서 54 업데이트까지 이어 학습(포화 지점, 긴 학습에서 end 하락 여부), 상한 21 GPU-h, GPU {0,4,5}, T062 뒤. T062 L2가 이어서 맡는다.
GRPO 강조(2026-12-07 사람 지시): 보고서를 "critic 없는 GRPO + residual Gaussian" 방향으로 수정. T066 GRPO vs PPO 짝지은 비교·비용·신호 그룹 비율 분석(GPU 0 GPU-h), T067 GRPO 그룹 크기 G=4/16(업데이트당 64 episode 고정, RoboTwin π0.5, GPU 0만, 상한 7.5 GPU-h).

## 현재 (2026-11-19 사람 지시): frozen π0.5(ManiSkill PutOnPlate) + residual RL을 PPO·GRPO·SAC·CrossQ·DAgger로 비교 (T022, GPU 0/1, 상한 10 GPU-h)
T021은 범위 축소: 알고리즘 smoke(PickCube MLP)와 RLinf 구현 요약까지만.

## 현재 방향 (2026-11-19): ManiSkill3 Frozen π0.5 × Representation-Aware Contrastive Critic
설계 문서(사람): /outputs/StochRL/repcritic_docs/ (E01–E09). Track A: RLinf PutOnPlateInScene25Main-v3 + RLinf/RLinf-Pi05-ManiSkill-25Main-SFT.
L1 수정: E01 직후 후보 다양성·Oracle-N 관문(T012에서 π0.5 best-of-16 ≈ 단일 샘플). E08 residual은 후순위. GPU 0,1 (사람 지시).
백로그: ~~T016 E01~~ → ~~T017 E02~~ → ~~T018 E03~~ → ~~T019 E04~~ (E07 No-Go) → ~~T020 E06~~ (제어 개선 주장 불가) → E09 최종 정리 여부 사람 결정. 사용 ≈8.2 GPU-h.

## (이전) 방향 2 (2026-11-18): DA-CGC — T013 관문 No-Go → 사람 결정 (a): T013b 5×5 + FiLM + demo warm start로 관문 재시도 (Decision-Aware Counterfactual Goal-Consistency RL, 기말 프로젝트)
gridworld PoC, goal-conditioned Double DQN + gated counterfactual Q-ranking. T013: Phase 0–1(shortcut 재현) 관문 후 Phase 3 비교. CPU 위주, GPU 0 ≤1 GB, 상한 3 GPU-h.
L1 수정: μ(oracle vs learned), B3 = gate 없는 정답 ranking, B6 = Q* 회귀 대조군, goal 인코딩 ablation, DQfD 비교.

## 현재 방향 3 (2026-11-18): AAPR (Action-Attributed Progress Reward, 기말 프로젝트)
2D stochastic inertial pushing + SAC. T014: 기대값 점검(AAPR ≈ progress − b(s)) + 관문 후 M4–M6 비교. 주 조건 = 지속·치우친 바람, 계산량 맞춘 augmentation 기준선 필수. CPU 위주, 상한 3 GPU-h.

## 폐기 (2026-11-18, 사람 결정): Compositional Contrastive RL
이유: T012에서 shortcut은 transport 방향이고 목적지 waypoint로 해결(H-dest 50/50), 후보 coverage 낮아 critic 재선택 No-Go.
~~T012 진단~~ (완료: shortcut은 transport 방향, H-dest 50/50, coverage 낮음 → critic은 목적지 추론 역할로 한정, VLM grounding과 비교 필요). 다음 단계 사람 결정 대기.
원래 T012 질문: LIBERO-Goal 새 조합에서 목적지 shortcut의 phase(handover)와 후보 coverage. VLA-shortcut-exps goal15 결과·코드 읽기 재사용. GPU 2, 상한 3 GPU-h.

## 현재 방향 (2026-11-18): Attention-Grounded RL for Shortcut-Resistant VLA (사람 설계서 v0.1)
L1 검토: P1(frozen π0.5 + residual SAC + attention 보상)은 T008c 근거로 실패 가능성 높아 보류. P0 진단만 먼저.
P0 질문: LIBERO-Object swap에서 π0.5 action expert→image attention이 (a) 지시 물체 j (b) 기억된 자리의 물체 (c) 원래 물체 i 중 어디를 따르고, 행동과 일치하는가.
주의: 같은 서버의 VLA-shortcut-exps 연구(π0.5 LIBERO shortcut, 위치 암기 H4, LIBERO-PRO, SAE)와 주제가 겹침 — 관계는 사람 결정 대기, 코드는 읽기만.
백로그: ~~T010 P0~~ (완료: attention은 기억 자리의 물체를 따름) → T011 P1 (사람 지시로 3 run 후 중단: 쌍 A E1 4/20, E3 6/20, E4 4/20, E0 5/20) → T015 P2 취소 (2026-11-18 사람 지시로 attention 실험 전체 중지). worktree·exp/attn-p0·exp/attn-rl·/workspace/stochrl_t010–t011 삭제, 요약은 /outputs에 남김. t011-A-E1-s1은 의도적 중지(stale, 재제출 안 함) → T011 P1 residual SAC + attention 보상 E0–E4 (사람 지시 "RL 효과까지 검증", 상한 10 GPU-h, T010 뒤 착수) → 결과에 따라 P2(adapter).

## 폐기 (2026-11-18, 사람 결정): 가상 손 trace 보상
이유: T009에서 손 trace 보상이 물체 궤적 보상보다는 낫지만, 같은 trace를 따라가는 controller를 RL이 넘지 못함.

## 이전 방향 (2026-11-17, 오후, 폐기)
Fully-simulated human hand trace reward for robot/VLA RL (사람 설계서 v1.0). ManiSkill 3, state PPO, Stage 0부터.
L1 검토로 고친 점: 주 비교 = 손+물체(S5) vs 물체만(X3, HuDOR arXiv 2410.23289), trace 추종 controller C0 기준선 필수,
PushCube는 smoke용, 주 과제는 접촉 전략이 중요한 과제, 할인 PBRS 주 보상 금지(T008c 교훈), 보상 단위 테스트 선행.
백로그: ~~T009 Stage 0~~ (완료: 손 > 물체 궤적, RL < trace 추종 controller) → Stage 0.5(embodiment) 여부 사람 결정 → Stage 1(GT+noise, 손 메시 필요).

## 이전 방향 (중단, 2026-11-17 오전)
Point cloud 기반 gripper goal + frozen VLA(π0.5, lerobot/pi05_libero_finetuned) residual RL. 아이디어 노트(사람, 2026-11-17).
차별점 후보: T004에서 frozen VLA가 instruction을 무시함(LIBERO-Object swap follow 2%) → instruction에 맞는 3D 기하 목표로 shortcut을 고칠 수 있는가.
유사 연구: Object-Centric Residual RL (Microsoft 2026; frozen VLA + 물체 6-DoF pose residual, 목표 물체는 사람이 지정).

## 이전 목표 (보류, 기록용)
고정 WAM(UVA)의 상상을 residual SAC의 보상에 쓰는 두 방식을 비교한다.
- 시간 기준 tracking 비용 (기존 제안서)
- 상상 경로 cost-to-go potential (새 방식, 최적 정책 보존)

설계 문서: https://claude.ai/artifact/YCViUHYmUBFwhwrM2y21Eg (PA-WFRL 보상 설계 비교)

## 가설 (문서 7절)
- H-a: 계획 품질이 높고 shift가 작으면 tracking ≥ potential
- H-b: shift가 크거나 계획이 자주 틀리면 potential > tracking (최종 성공률)
- H-c: 부호 있는 gap vₜ 입력이 두 보상 모두에 도움
- H-d: potential + 작은 tracking 혼합이 두 조건에서 안정적

## 적용 범위
> 2026-11-16 전환: UVA/PushT 계획은 보류. LeRobot + Cosmos3 Edge(LIBERO)로 옮긴다. 아래 PushT 범위는 기록용.

- 주 실험: PushT 물리 shift (마찰·질량·PD 이득 중 pilot으로 선택)
- 2축: PushT 물체 위치 OOD
- 선택: PushT 목표 이어 붙이기 (pusht_multitask)
- LIBERO-10: 향후 과제. 무게·마찰 shift 반응만 pilot에서 확인

## 백로그
1. ~~T001 환경 설정~~ (완료, exp/env-setup)
2. ~~T002 pilot~~ (완료, exp/pilot)
3. ~~T003 UVA 코드 제거 + LeRobot 서브모듈 + Cosmos3 Edge 환경~~ (완료, exp/lerobot-setup)
4. ~~T004 LIBERO-Object instruction swap~~ (완료: 가설 기각, 영상도 shortcut)
   가설(사람): LIBERO-Object는 instruction↔scene 1:1이라 shortcut 위험. 영상은 instruction을 따르고 행동은 scene shortcut을 따른다.
5. ~~T005 base Cosmos3-Edge world model swap~~ (중지: base 모델이 LIBERO 장면에서 생성 안 됨, 사람 판단)
6. ~~T006 handover PoC~~ (완료: shortcut은 위치, handover로 해결, 남은 실패는 place)
7. ~~T007 GraspGen~~ (완료: 필터 top-k lift 87.2%)
8. T008 residual RL PoC → T008b(그리퍼 수정) → T008c(디버그): RL 최선 1/20, oracle controller 20/20. 다음 방향 사람 결정 대기
9. (T008 뒤) SF critic
10. 보류: UVA 상상 보상 비교 (문서 9절)

## 결정
- 2026-11-15: PushT를 주 환경으로. 기본 damping=0이라 damping으로는 마찰을 키울 수 없음 → env 수정 필요
- 2026-11-15: r_task는 성공 시 +1 sparse, 모든 변형에 같은 입력
- 2026-11-15: pilot은 GPU 0에서 진행 (사용자 지시)
- 2026-11-16 (T001): UVA 상상 = t+4/8/12/16 4프레임, 1회 0.53 s. 에이전트는 상상에서 흐려짐 → z는 T 포즈만.
- 2026-11-16 (T002): 주 shift 축 = block_mass_scale(agent_mass=10, 기준선 dyn_m10), 단계 ×3/×5/×10.
  위치 OOD는 벽에서 떨어진 드문 위치만 범위 안, 벽·모서리(방문 밀도 하위 5%)는 범위 밖 → 계획별 방문 밀도로 층화.
  E = 색 마스크 + T 템플릿 맞춤 (0.9 px / 0.37°), 학습 불필요. LIBERO 무게 shift는 효과 미미 → 제외.
- 2026-11-16: UVA 사용 중단 (사람 결정). 이유: 상상이 짧고(1.6 s) PushT 질량 shift에서는 상상 방향 ≈ 목표 방향이라 Φ_img가 Φ_goal과 구분되지 않을 위험, 모델이 작고 오래됨.
  → LeRobot 최신 버전 서브모듈 + Cosmos3 Edge(4.6B, 상상 영상 출력, LIBERO-10 95–97%). Nano(16.5B)는 4090 24GB에 안 들어감.
  UVA pilot 코드는 exp/env-setup, exp/pilot 브랜치에 보존(main 미병합).
- 2026-11-17: 방향 전환 → point cloud gripper goal + frozen VLA residual RL. 먼저 RL 없이 oracle 목표 handover PoC(T006).
  grasp 추정기 = GraspGen(PTv3 encoder, diffusion, Franka Panda ckpt, 물체 point cloud 입력). 대안 M2T2. 언어 grounding은 당분간 sim segmentation.
  SF critic은 residual RL이 동작한 뒤로 미룸.
- 2026-11-17: frozen VLA = π0.5 (사람 지시, Cosmos3 Edge 대신). T006은 π0.5로 H0 shortcut 기준선부터 다시 잰다.

## 정리 (2026-11-17)
- 사람 판단: 지금까지 PoC가 모두 실패 → 중단.
- 삭제함: 실험 worktree 10개(venv 포함), exp/* 브랜치(로컬·origin), /workspace/stochrl_t001–t008c 원자료, /cache/graspgen.
  위 기록과 EXPERIMENTS.md에 나오는 브랜치 이름은 이제 존재하지 않는다.
- 남김: /outputs/StochRL(요약·그림·runs·results.tsv·task 명세), 아티팩트(연구 노트, PushT OOD 결과, PA-WFRL 설계 문서), 이 파일과 EXPERIMENTS.md.
- main에는 여전히 UVA 원본 코드가 있다(UVA 제거·LeRobot 서브모듈은 exp/lerobot-setup에만 있었고 병합 전에 삭제됨).

## GPU 예산
- 사용 가능: GPU 0 (RTX 4090). GPU 1·2는 다른 사용자 사용 중
- 2026-11-18: GPU 0이 다른 사용자로 점유 → 사람 결정으로 T010·T011은 GPU 2. GPU 3은 VRAM이 일정 이상이면 문제가 있어 사용 금지.
- 총 예산: 미정 — T001의 추론 시간 측정 후 본 실험 규모와 함께 정한다
- pilot(T001+T002): 상한 10 GPU-h → 사용 3.9 GPU-h
- (보류) UVA 본 실험 추정 400–700 GPU-h
- 2026-11-17: T006 상한 5, T007 상한 2, T008 RL PoC 상한 10 GPU-h (GPU 0). 그 이상 본 실험 예산은 PoC 뒤 사람과 결정

## 정리 (2026-11-23, 사람 승인 "추천안대로 삭제")
- 남김
  - worktree: repcritic(공용 .venv·RLinf), vla-residual, residual-seeds, residual-input
  - 데이터: /workspace/stochrl_t017, t022, t023
  - checkpoint: t022-grpo-s0, t030-grpo-s1/s2, t032-grpo-e0-s0/1/2, t029-ppo-hold-s0
  - 기록: /outputs/StochRL 요약·tasks·results.tsv 전부, 각 run의 metrics.json·STATUS
- 삭제
  - 폐기 아이디어 worktree 21개(브랜치는 origin에 남음)
  - /workspace/stochrl_t016·t018–t021·t024·t026·t028–t032·t035–t040
  - 위 외 run의 checkpoint
- 정리 후속(2026-11-28): 11-23 정리 때 `/workspace/stochrl_t016/maniskill_assets`(ManiSkill asset, 모든 worktree run.sh가 symlink로 참조)를 함께 지운 실수가 있었다. T042 L2가 같은 HF revision(RLinf/maniskill_assets@c23fc18)을 `/workspace/stochrl_t042/maniskill_assets`에 다시 받았다. 기존 경로는 `/workspace/stochrl_t016/maniskill_assets → /workspace/stochrl_t042/maniskill_assets` symlink로 복구했다. **`/workspace/stochrl_t042/maniskill_assets`는 지우지 않는다.**
