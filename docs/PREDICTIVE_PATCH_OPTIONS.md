# 예측 엔트로피 패칭 옵션

**Language:** 한국어 | [English](en/PREDICTIVE_PATCH_OPTIONS.md)

## 설계 범위

패치 경계 정책과 다음 바이트 확률 예측기를 독립적으로 선택할 수 있습니다. 예측기는 현재 위치 `t`까지 관측된 바이트만 보고 다음 바이트의 분포를 계산합니다. 예측 엔트로피는 다음과 같이 비트(bits) 단위로 정의됩니다.

$$H = -\sum p(v) \log_2 p(v)$$

인덱스 `t`에서 계산한 $H$ 는 `t` 다음 바이트에 대한 예측 엔트로피이며, 경계 조건이 충족되면 `t`에서 현재 패치를 종료합니다.

- 기존 관측 빈도 기반 방식은 `entropy`, 기존 2바이트 문맥 확률표는 `predicted`의 기본 `table` 방식입니다.
- 신경망 기반 예측기는 별도로 학습한 뒤 동결(freeze)해 패치 경계 계산에 사용합니다.
- 각 예측기 옵션은 논문에서 제안된 원리를 적용한 참조 구현이며 원 논문의 전체 모델 규모와 커널을 복제하지 않습니다.

## 논문별 반영과 한계

| 참고 논문 | 반영한 원리 | 옵션 및 현재 한계 |
| --- | --- | --- |
| [BLT](https://arxiv.org/html/2412.09871) | 소형 자기회귀 바이트 LM의 다음 바이트 엔트로피, 전역 임계값 및 직전 대비 상승 기준 | `transformer` 예측기, `global` 및 `relative` 경계 규칙. 원 논문의 예측기 규모와 학습량은 재현하지 않음 |
| [MatMul-free LM](https://arxiv.org/html/2406.02528) | 3값 가중치와 선형화된 게이트 순환 혼합 | `mlgru` 예측기와 독립적인 3값 양자화. 부동소수점 참조 연산이며 곱셈 없는 전용 커널은 없음 |
| [BitNet b1.58](https://arxiv.org/html/2402.17764) | 평균 절댓값 기반 3값화, 활성값 양자화, 학습용 고정밀 가중치 | `ternary_mean`, 활성 비트 옵션. STE 기반 모의 양자화 |
| [BitNet Reloaded](https://arxiv.org/html/2407.09527) | 소형 모델에서 평균·중앙값 스케일 및 활성 양자화 비교 | `ternary_median`, 활성 4·8·16비트 (입력별 대칭 스케일) |
| [When are 1.58 bits enough?](https://arxiv.org/abs/2411.05882) | 양자화 효과의 모델·과제 의존성과 커널 종속성 | `none` 기준군과 동일 조건 비교를 지원 |
| [Gated Delta Networks](https://arxiv.org/html/2412.06464) | 감쇠와 키 오차 기반 상태 갱신 결합 | `gated_delta` 단일 헤드 참조 예측기 (고속 청크 커널 없음) |
| [Griffin](https://arxiv.org/html/2402.19427) | RG-LRU의 입력·순환 게이트와 안정적 상태 갱신 | `rg_lru` 순환 예측기 (전체 하이브리드 구성 아님) |
| [Mamba](https://arxiv.org/html/2312.00752) | 입력 의존 선택적 상태 공간 모델 | `selective_ssm` 대각 상태 참조 구현 (fused selective scan 없음) |

## 주요 옵션

- **`--patching`**: `entropy`, `fixed`, `predicted`를 지원합니다. 아래 경계·예측기 옵션은 `predicted`에서 적용됩니다.
- **`--predictive-rule`**:
  - `global`: $H \ge \text{predictive-threshold}$ 일 때 패치를 종료합니다.
  - `relative`: 직전 $H$ 대비 상승폭이 `relative-threshold` 이상일 때 패치를 종료합니다.
- **`--patch-size` / `--min-patch-size`**: 패치의 최대·최소 바이트 길이입니다.
- **`--patch-boundary unicode`**: UTF-8 스칼라가 끝날 때까지 패치 경계를 늦춥니다. 최대 길이를 최대 3바이트 초과할 수 있으며, 잘못된 UTF-8 시퀀스는 오류로 처리합니다. 문자소나 단어 경계까지 보장하지는 않습니다.
- **`--entropy-model`**: `table`, `transformer`, `mlgru`, `rg_lru`, `gated_delta`, `selective_ssm` 중 선택합니다. 신경망 예측기는 고정 길이 이동 창을 사용하며 본 모델 학습 중 가중치를 동결합니다.
- **`--predictor-quantization` / `--predictor-activation-bits` / `--predictor-sparsity`**:
  - 양자화: `none`, `ternary_mean`, `ternary_median`, `int8`
  - 활성 비트: `0`, `4`, `8`, `16`
  - 희소화: `none`, `2:4` (선형층 4개 가중치 중 절댓값 상위 2개 유지)
  - 모두 부동소수점 모의 구현이며 실제 압축이나 속도 향상을 보장하지 않습니다.
- **`--calibrate-patch-bytes` / `--calibration-documents`**: 학습 문서 표본에서 목표 평균 패치 길이에 가장 가까운 임계값을 자동 보정합니다.

## 비교 기준 및 주의 사항

- 검증셋은 예측기 학습에서 엄격히 제외합니다.
- 학습 데이터 지문(fingerprint)이 다른 예측기 체크포인트는 로드 시 거부됩니다.
- 비교 시에는 같은 데이터 순서와 시드로 검증·시험 BPB, 평균 바이트/패치, 처리량, 최대 메모리, 생성 일관성을 함께 측정하며 예측기 학습 비용도 별도 합산합니다.
- 참조 구현은 이동 문맥 창을 반복 계산하므로 특히 순환 예측기에서 속도가 느릴 수 있습니다.
