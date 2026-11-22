# T041 — JitRL 1단계 오프라인 확인: 사전 등록

- 날짜: 2026-11-22. 브랜치 `exp/jitrl-offline`(`exp/repcritic-e04` 69ac0bc에서 분기).
- **이 문서는 val/test 점수를 보기 전에 커밋한다.** CPU만 쓴다. VLA·GPU·새 rollout은 쓰지 않는다.
- 질문: 학습 없는 kNN return 메모리(JitRL, arXiv 2601.18510)로 추정한 advantage가 frozen π0.5 후보 chunk의
  같은 상태 순위를 T019 critic(0.544)과 action-only(0.543)보다 잘 맞히는가?

## 1. 데이터 (T019 `data.npz` 그대로)
- 상태 표현 z: T018 cache `feat_vlm17_img_mean`(VLM 17층 이미지 token 평균, 2048d).
  train 결정으로 표준화 → ±5 clip → train PCA 128차원 → L2 정규화(cosine 거리). **고정**(val 탐색 안 함).
- 행동 a: `chunk_model[:5, :7]`(실행 K=5 step, 모델 정규화 공간) 35차원. train 메모리 기준 차원별 표준화. **고정**.
- **메모리** = T017 train split만:
  - buffer: 성공 전 결정(3501행). 결과 G = `success_once`(succ) 또는 MC 할인 return `value`(ret, γ=0.98/step).
  - branch: train 160 상태 × 16 후보(2560행). G = `b_y`(succ) 또는 `b_q`(ret). oracle 상태 cand 0–7은 4 continuation 평균.
  - "메모리 상태" = 결정 행. branch 상태는 그 결정 행과 같은 상태로 묶는다(buffer 1행 + branch 16행).
- 질의: val(117 상태)·test(120 상태) branch 후보 16개. 질의 상태의 episode는 메모리에 없다(split 분리).

## 2. 추정기 (모두 학습 없음)
N_k(s) = cosine 거리 기준 가장 가까운 메모리 **상태** k개(그 상태들의 모든 행 포함).
- **J1 (JitRL 원형)**: train 메모리 행동을 k-means(C개, seed 0, train 메모리로만 fit)로 이산화.
  Q̂(s,a) = N_k(s) 안에서 cluster(a)와 같은 cluster 행의 G 평균, V̂(s) = N_k(s) 전체 G 평균.
  같은 cluster 행이 없으면 Q̂ = V̂(→ Â=0, 보너스 없음 — 오프라인이라 탐색 보너스는 의미 없음). Â = Q̂ − V̂.
  같은 상태 순위만 보므로 max|A| 정규화·β·사전 확률 항(π_θ에서 직접 샘플 → 상수)은 순위를 바꾸지 않는다.
- **J2 (연속 kernel, Nadaraya–Watson)**: Q̂(s,a) = Σ_{j∈N_k(s)} w_j G_j / Σ w_j, w_j = exp(−‖a−a_j‖²/(2h²)).
  h = c × (train 메모리 행동 쌍 거리 중앙값).
- **대조군 (a) 상태 무시**: J2와 같은 kernel을 메모리 전체(상태 무시)에 적용. 보조로 (a′) J1 cluster의 전체 메모리 G 평균.
- **대조군 (b) 무작위**: 상태마다 i.i.d. 균등 점수(seed 20개 평균).
- **탐색용(판정에 안 씀) J3**: J2와 같지만 G 대신 branch 행만 쓰고 같은 메모리 상태 안에서 평균을 뺀 G − Ḡ_state
  (T019 권고 3의 "같은 상태 baseline" 형태).
- 비교 숫자: T019 critic `Geo_q_buf+br` 0.544[0.501,0.586](체크포인트로 CPU 재계산 시도), action-only 선형 0.543
  (`e04_actiononly`와 같은 절차로 재계산), noise 천장 0.81[0.79,0.84](T019 값 인용).

## 3. 하이퍼파라미터 (val에서만 선택, 기준 = val `conc_1c`)
- 라벨 ∈ {succ, ret} (J1·J2·(a) 각각)
- k ∈ {5, 10, 20, 50, 100, 200, 500} (J1·J2·J3)
- C ∈ {4, 8, 16, 32, 64} (J1, (a′))
- c ∈ {0.1, 0.2, 0.3, 0.5, 1, 2, 4} (J2·(a)·J3)
- 같은 val 점수면 격자 앞쪽(작은 k, 작은 C, 작은 c, succ)을 고른다.

## 4. 평가
- 주 지표: T019 정의 그대로 test 120 상태 `conc_1c`(결과가 다른 후보 쌍의 같은 상태 일치도, 점수 동률 0.5),
  상태 bootstrap 2000회 95% CI(T019 `boot_conc`, seed 0).
- paired 차이: J1 − (a), J2 − (a)(같은 bootstrap 상태 표본), J − T019 critic(재계산이 되면).
- 보조: test oracle 15 상태 `conc_or`, pick gain.
- 보조(가능하면): T040 branch 83 상태(T026/T031, 12 후보 × 4 반복, `u0_ind` 제외) pairwise acc(T040 정의).
  이 상태들은 T017 train episode 출신이므로 **그 episode의 메모리 행을 빼고**(leave-episode-out) 평가한다.
  T040 out-of-fold critic 0.634 / action-only 0.548과 나란히 둔다(같은 숫자의 재계산은 하지 않음).
- 민감도 표(val): k, c, C별 val conc.
- 메모리 크기 곡선: train episode 10/30/100%(10·30%는 부분집합 seed 5개 평균), 각 크기에서 val로 다시 고른 설정의 test conc.

## 5. 판정 (사전 등록)
- **2단계(closed-loop) 후보**: J1 또는 J2(val로 고른 설정)의 test conc가
  (i) 대조군 (a)보다 확실히 높고(paired 차이 95% CI 하한 > 0), **그리고** (ii) T019 critic 0.544보다 높다(점추정).
  → 2단계를 **제안만** 한다. 실행은 사람 결정.
- **No-Go**: 위를 만족하지 못하면 "후보 분포가 좁고 결과 잡음이 커서 non-parametric advantage로도 순위가 안 나온다"고
  결론 낸다. J3·T040 결과는 판정에 쓰지 않고 해석에만 쓴다.
- 메모리 곡선은 판정에 쓰지 않는다(JitRL "경험이 쌓이면 좋아진다" 주장의 확인용).
