# T047 OOD 변형 평가 — 실행 계획 (GPU 1 전용, 상한 5.0 GPU-h)

- 정책: B0(residual 0), GRPO s0/s1/s2(t022-grpo-s0, t030-grpo-s1/s2 step 27), PPO s0(재학습 `t047-ppo-s0`:
  exp/vla-residual 47a4d76 worktree의 `run.sh ppo 0` = t022-ppo-s0와 같은 커밋·config·seed), PPO-hold s0(t029), 선택 E0 s0(t032, zero_vlm).
- 환경 9개: ID(Main-v3, obj_set=train, T022 held-out 128) + Vision(Image, Texture05, Whole05) + Semantic(Carrot, Plate,
  Instruct) + Execution(Position, EEPose), OOD는 obj_set=test.
- 호환 확인(`t047_probe.py`, GPU 1): 9개 모두 같은 control mode(`arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos`),
  같은 obs(main_images 480x640, states 8, task_descriptions), 같은 action space. 추가 asset 필요 없음(more_carrot/more_plate/more_table이
  기존 81 MB에 있음). Plate test의 지시는 "put carrot on cloth", Carrot test는 다른 물체 이름, Instruct는 문장 변형.
- id: OOD env는 seed 47로 [0, total_num_trials)에서 뽑은 서로 다른 id 128개(EEPose total 1.15e10이라 randperm 대신 순차 추출).
  모든 정책이 같은 id·같은 π0.5 noise((eid, 결정)로 seed) → paired. 정책 행동 = MLP 평균(RLinf eval mode).
- 코드: `core.py`에 `vla_residual.env_id / obj_set / eval_eids`(기본값 null = 기존 동작), `ood_eval.py`(한 프로세스 = 한 env,
  모든 정책), `t047_chain.sh`(GPU 1 harness lock 보유, 단계마다 GPU 1 < 1000 MiB 대기, 예산 가드), `analyze_t047.py`.
- smoke(ID, GPU 1): B0 0.531/0.500, GRPO s0 0.766/0.664 (RLinf 학습 중 eval 0.742/0.625와 일치). B0는 RLinf eval의
  0.586/0.570보다 낮다 — 이전에도 본 standalone vs RLinf B0 차이(원인 미해결). 비교는 이 도구 안에서 paired로만 한다.
- 비용: 정책×env 1개 ≈ 195 s(≈0.054 GPU-h) + env마다 로드 ≈ 1 min. 예상: 기존 5정책×9env ≈ 2.6, PPO 학습 ≈ 1.3,
  PPO eval ≈ 0.6 → ≈ 4.6 GPU-h. 넘을 것 같으면 PPO-hold → VisionWhole05 → Plate 순으로 뺀다(chain이 그 순서로 마지막에 돈다).
