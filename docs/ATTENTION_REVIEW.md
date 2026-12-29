# 어텐션 대체 후보 및 수치 진단 검토

**Language:** 한국어 | [English](en/ATTENTION_REVIEW.md)

GenSeed의 글로벌·디코더 어텐션 구조와 대체 후보들을 인과성, 표현력, 연산·메모리 비용, 구현 위험 관점에서 비교 정리한 기술 검토 문서입니다.

## 핵심 결론

1. **글로벌 블록은 SDPA 기반 causal self-attention을 기본 유지합니다.** 신규 CLI 모델은 GQA를 기본 선택하며, PyTorch SDPA의 native `enable_gqa=True` 경로를 우선 사용하고 구버전에서는 명시적 K/V 반복으로 호환합니다.
2. **선형 어텐션·SSM·RG-LRU·minGRU로 글로벌 어텐션을 전면 교체하지 않습니다.** 이들은 `--block-recurrence` 옵션으로 유지해 글로벌 어텐션과 병행하는 보조 순환 기억으로 비교합니다.
3. **디코더 로컬 어텐션은 기본 비활성 옵션으로 둡니다.** 기존 64바이트 창 실험에서 검증 손실 이득(`0.0009 bits/byte`) 대비 CPU 시간 증가(약 48%)가 컸기 때문입니다.
4. **자연로그·이진로그 단위와 순환 감쇠 진단을 명확히 분리합니다.** 엔트로피와 BPB는 bits($\log_2$) 단위로, 순환 게이트 유지 계수 $a$ 는 e-fold 길이($-1/\ln a$)와 누적 유지율($\exp(\sum \ln a_j)$)로 계측합니다.

## 후보 비교 요약

| 후보 | 인과성 | 시간 복잡도 | 상태·KV 메모리 | QKV 파라미터 | 판정 |
| --- | --- | --- | --- | --- | --- |
| **SDPA Causal MHA** | 명확 | $O(T^2 d)$ | $O(T^2)$ (SDPA 융합 가능) | $3d^2 + d^2$ | 기본 구현 |
| **GQA ($g < h$)** | 명확 | $O(T^2 d)$ | KV $g/h$배 | $d^2(1 + 2g/h) + d^2$ | 신규 CLI 기본값 (`g = h/2`) |
| **Sliding-window / Hybrid** | 명확 | $O(TWd)$ | $O(TW)$ | 유사 | 옵션 유지 (기본 비활성) |
| **Linear Attention / `gated_delta`** | 명확 | $O(Td^2)$ | $O(d^2)$ | 유사 | 글로벌 대체 비권장, 순환 옵션 유지 |
| **Selective SSM (`selective_ssm`)** | 명확 | $O(Tdn)$ | $O(dn)$ | 별도 | 순환 옵션 유지 |
| **RG-LRU / minGRU** | 명확 | $O(Td)$ | $O(d)$ | 별도 | 저비용 순환 기준군 유지 |
| **Conv / Token Mixing** | 별도 설계 필요 | $O(T)$–$O(T\log T)$ | 낮음 | 별도 | 후순위 |

## 주요 검토 내용

### 1. SDPA 및 GQA

- `nn.MultiheadAttention`의 수동 bool 마스크 규약과 양자화 경로를 통합하기 위해 명시적 `qkv` 투영 + `F.scaled_dot_product_attention(..., is_causal=True)`로 정리했습니다.
- GQA는 QKV 투영 파라미터와 향후 KV 캐시 메모리를 줄여 주지만, 현재 생성 경로는 접두부를 매 스텝 재계산하므로 추론 캐시 이득은 아직 실현되지 않았습니다.
- 소형 폭(`width=32/64`)에서는 절감 폭이 작으므로, `g=h`(full MHA) 대조군과 함께 품질·처리량을 비교하는 것을 원칙으로 합니다.
- 활성화 기반 비대칭 헤드 그룹화(AsymGQA 계열)는 기존 MHA 체크포인트의 오프라인 변환 후보로 남겨 두었습니다.

### 2. 로컬·슬라이딩 윈도 어텐션

- 바이트 디코더의 핵심은 **완료된 패치 요약에 대한 교차 어텐션**이며 로컬 자기 어텐션으로 대체하지 않습니다.
- 글로벌 블록에 슬라이딩 윈도를 적용하면 문서 단위 장거리 패치 참조를 잃을 수 있으므로, 긴 문맥의 별도 하이브리드 실험에서만 비교합니다.

### 3. 선형 어텐션 및 순환 기억(`gated_delta`, `selective_ssm`, `rg_lru`, `mlgru`)

- `gated_delta`는 `width × width` 상태를 사용해 큰 폭에서 순차 Python 루프 비용이 빠르게 커집니다.
- `selective_ssm`, `rg_lru`, `mlgru`는 문서 단위 상태 초기화를 따르는 보조 순환 축으로 유지하며, 단순 유지 계수 수치뿐 아니라 과거 입력 교란이나 순환 경로 제거 시 BPB 변화로 실제 기억 활용도를 검증합니다.

## 수치·양자화 진단 기준

- **엔트로피·BPB 단위**: `torch.special.entr` 등 nats 기반 출력은 $\log_2 e$ 를 곱해 bits 단위로 통일합니다.
- **순환 기억 감쇠**: 누적 유지율 $R = \prod a_j = \exp(\sum \ln a_j)$ 와 구간 e-fold 길이 $-n / \sum \ln a_j$ 를 로그 합으로 계산해 언더플로를 방지합니다.
- **양자화 출력 오차**: 가중치 자체의 상대 MSE 외에 실제 입력 $X$ 에 대한 출력 오차

$$E_{\text{output}} = \frac{\|(W - Q)X\|_F^2}{\|WX\|_F^2 + \epsilon}$$

을 평가 전용 진단으로 분리 측정해 투영별 민감도를 확인합니다.

## 참고 문헌

- [Optimised Grouped-Query Attention Mechanism for Transformers](https://openreview.net/forum?id=13MMghY6Kh)
- [Cost-Optimal Grouped-Query Attention for Long-Context Modeling](https://aclanthology.org/2025.emnlp-main.272/)
- [PyTorch SDPA Documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
