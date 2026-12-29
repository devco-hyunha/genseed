# 메인 블록 옵션

**Language:** 한국어 | [English](en/MAIN_BLOCK_OPTIONS.md)

이 옵션들은 라우팅되는 글로벌 블록의 어텐션, FFN, 선택적 순환 투영에 적용됩니다. 엔트로피 예측기는 별도의 독립 옵션을 사용합니다.

| 옵션 | 허용 값 | 기본값 |
| --- | --- | --- |
| `--block-quantization` | `none`, `ternary_mean`, `ternary_median` | `none` |
| `--block-recurrence` | `none`, `mlgru`, `rg_lru`, `gated_delta`, `selective_ssm` | 신규 CLI 실행 시 `selective_ssm` |
| `--block-activation-bits` | `0`, `4`, `8`, `16` | `0` |
| `--block-state-size` | 양의 정수 (`selective_ssm`에서 사용) | `4` |
| `--kv-heads` | query head 수의 양의 약수 (GQA의 K/V head 수) | 신규 CLI 실행 시 짝수 query head의 절반 |
| `--layer-loop-start` | 루프 본문의 첫 레이어 인덱스 (0-based) | 루프 활성 신규 실행 시 `2` |
| `--layer-loop-layers` | 파라미터를 재사용하는 연속 레이어 수 | `3` |
| `--layer-loop-count` | 루프 본문 총 평가 횟수 (`1`이면 비활성) | 8레이어 이상 신규 실행 시 `4` |

## 어텐션과 GQA

컨텍스트 블록은 인과적 scaled dot-product attention(SDPA)을 사용합니다. GQA는 설정된 query head 수를 유지하면서 각 key/value head를 여러 query head가 공유합니다.

- 신규 CLI 실행에서는 query head 수가 짝수일 때 절반의 K/V head를 기본 선택하며 `--kv-heads`로 변경할 수 있습니다.
- Python `Config` 직접 생성이나 `kv_heads`가 없는 기존 체크포인트는 기존 multi-head 레이아웃을 유지합니다.
- 지원하는 PyTorch 버전에서는 확장되지 않은 K/V 텐서를 `enable_gqa=True`로 SDPA에 전달하고, 구버전에서는 명시적 반복(fallback)을 사용합니다.
- 실제 속도 및 메모리 절감 효과는 사용하는 백엔드와 장치에 따라 다릅니다.
- 로컬 디코더와 바이트 디코더는 별도의 어텐션 모듈을 유지합니다.

## 레이어 루핑

8레이어 이상의 신규 CLI 모델은 기본적으로 2–4번 레이어(0-based)를 총 4회 반복 평가합니다.

- 루프는 레이어 파라미터를 재사용하며 패스 사이에 잔여 스텝 보간(remaining-step interpolation)을 적용합니다.
- 학습 시 각 루프 예측의 다음 바이트 손실을 결합(기본 산술평균, `--loop-loss-aggregation geometric`으로 기하평균 선택 가능)하고, 최종 예측은 남은 레이어를 통과한 뒤 산출합니다.
- 루핑은 연산량을 증가시키며, 정확한 증가 폭은 라우팅에 따라 달라집니다.
- 루핑은 그룹 라우팅이 없는 단일 세그먼트 구성에서 지원됩니다.

## 순환 기억 블록

기존 라우팅과 블록 선택 구조는 그대로 유지됩니다. 각 순환 블록은 자신에게 라우팅된 패치들의 인과적 시퀀스를 처리합니다.

- 순환 상태는 해당 순전파(forward pass)에 국한되며 문서마다 초기화됩니다.
- 가중치를 공유하는 블록은 순환 모듈도 공유합니다.
- 현재 생성 경로는 접두부를 매 스텝 다시 계산하므로 영속적인 증분 순환 캐시는 없습니다.
- 순환 구현은 순차 PyTorch 루프를 사용합니다. `gated_delta`는 `width × width` 크기의 상태를 사용하므로 모델 폭이 커질수록 비용이 증가합니다.

### 논문 근거

| 축 | 옵션 | 참고 원리 |
| --- | --- | --- |
| 가중치 양자화 | `ternary_mean` | [BitNet b1.58](https://arxiv.org/abs/2402.17764) — 절댓값 평균 기반 3값 양자화 |
| 가중치 양자화 | `ternary_median` | [BitNet b1.58 Reloaded](https://arxiv.org/abs/2407.09527) — 절댓값 중앙값 변형 |
| 순환 | `mlgru` | [minGRU](https://arxiv.org/abs/2410.01201) — 게이트 기반 선형 순환 |
| 순환 | `rg_lru` | [Griffin](https://arxiv.org/abs/2402.19427) — 입력 의존 감쇠 순환 |
| 순환 | `gated_delta` | [Gated Delta Networks](https://arxiv.org/abs/2412.06464) — 게이트와 델타 규칙 갱신 |
| 순환 | `selective_ssm` | [Mamba](https://arxiv.org/abs/2312.00752) — 입력 의존 선택적 상태 공간 갱신 |

현재 구현은 각 논문의 전체 아키텍처를 복제한 것이 아니라, 핵심 갱신 원리를 라우팅된 패치 블록에 적용한 참조 구현입니다.

## 모의 양자화

3값 가중치(`ternary_mean`, `ternary_median`)와 활성값 비트 제한(`4`, `8`, `16`)은 straight-through estimator(STE) 기반 모의 양자화(fake quantization)를 사용합니다.

- 파라미터는 부동소수점으로 저장되며, 압축 저장이나 전용 저정밀도 커널은 포함하지 않습니다.
- 따라서 이 참조 구현만으로 추론 속도나 메모리 절감을 보장하지 않습니다.

## 사용 예시와 체크포인트 호환

```powershell
python -m genseed --block-quantization ternary_mean --block-recurrence mlgru --steps 100 --checkpoint run.pt
```

- 선택한 플래그는 체크포인트 설정에 저장되며 생성 시 그대로 사용됩니다.
- 기존 체크포인트를 `--resume` 또는 `--init-from`으로 불러올 때 저장된 구성과 다른 블록 옵션을 명시하면 오류로 거부됩니다. 블록 옵션을 바꾸려면 새 모델로 시작해야 합니다.
- Python `Config`의 기본 `block_recurrence`는 `none`이며, 기존 체크포인트는 저장된 원래 설정(비양자화·비순환 기본값 포함)으로 로드됩니다.
