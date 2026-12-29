# GenSeed (Python)

**Language:** 한국어 | [English](README.en.md)

PyTorch 기반의 바이트 레벨(UTF-8) 언어 모델 실험 프로젝트입니다. 동적 패칭(Byte Latent Transformer 방식), 조건부 블록 라우팅, N-gram 해시 임베딩 및 임시 후보 사전, 세그먼트(Segment) 체인 확장과 가중치 예산 기반 선택 로딩을 구현하고 정량 실험으로 검증합니다.

## 주요 특징

- **바이트 인코더 → 패치 글로벌 블록 → 바이트 디코더**: 토크나이저 없이 UTF-8 바이트 시퀀스를 직접 처리하며, 모든 패치 경계와 디코더 교차 어텐션은 엄격한 인과성(causality)을 유지합니다.
- **동적 패칭**: 고정 길이(`fixed`), 관측 엔트로피(`entropy`), 별도 예측기 기반 예측 엔트로피(`predicted`)와 UTF-8 스칼라 경계 정렬을 지원합니다.
- **조건부 라우팅과 기억 모듈**: 패치 표현과 배정량(`--router-quota`)에 따라 선택 블록을 활성화하며, 학습 가능한 3–8바이트 해시 임베딩과 요청 단위 임시 후보 사전을 비교·결합할 수 있습니다.
- **메인 블록 확장 옵션**: SDPA 기반 causal self-attention 및 GQA(`--kv-heads`), 레이어 파라미터 공유 루핑(`--layer-loop-*`), 모의 3값 양자화(`ternary_mean`, `ternary_median`), 패치 단위 순환 기억(`selective_ssm`, `rg_lru`, `mlgru`, `gated_delta`)을 지원합니다.
- **세그먼트(Segment) 체인 확장과 선택 로딩**: 기존 가중치를 동결하고 기여도 0에서 시작하는 추가 세그먼트를 붙여 확장할 수 있으며, 추론 번들로 내보낸 뒤 기기의 가중치 예산(MiB)에 맞춰 기본 모델만 로드하거나 확장 세그먼트를 선택적으로 로드할 수 있습니다.

## 설치 및 빠른 시작

요구 사항: Python 3.10+, PyTorch 2.4+, NumPy 1.24+

```powershell
python -m pip install -e ".[test]"
python -m pytest -q
```

내장 소형 예제로 배선·인과성 및 기억/라우팅 조건 대조를 실행합니다.

```powershell
python -m genseed --steps 100 --patching entropy --memory both --compare
```

CLI는 손실, bits/byte(BPB), 블록 사용률, 임시 사전 지표와 생성 샘플을 JSON으로 출력합니다. `--compare`는 동일 시드·데이터에서 정적 경로, 라우팅만, 해시만, 임시 사전만, 두 기억 방식 결합을 한 번에 비교합니다.

## 사용자 코퍼스 학습

`--data`에 `train.jsonl`, `validation.jsonl`, `test.jsonl`이 포함된 디렉터리를 지정합니다.

- 일반 언어 모델링: `{"text": "문서 본문", "source": "출처 ID"}`
- 질의응답(답변 바이트에만 손실 계산): `{"prompt": "질문: ...\n답변: ", "completion": "정답", "source": "qa"}`

동일한 내용의 문서나 프롬프트는 서로 다른 분할에 중복 포함되지 않도록 검증됩니다.

```powershell
python -m genseed --data ./corpus --limit 2048 --steps 5000 --memory both --patching entropy --validation-every 500 --checkpoint-every 500 --checkpoint run.pt
```

### 체크포인트 저장, 재개 및 미세 조정

```powershell
# 저장 및 동일 코퍼스 재개
python -m genseed --steps 25 --checkpoint run.pt
python -m genseed --resume --steps 25 --checkpoint run.pt
python -m genseed --rollback --steps 0 --checkpoint run.pt

# 기존 가중치로 새 코퍼스/과제 시작
python -m genseed --init-from run.pt --data ./qa --limit 2048 --lr 0.0003 --steps 1000 --checkpoint qa.pt
```

- `--resume`은 모델 가중치, 최적화기 상태, 코퍼스 읽기 위치, 난수 상태, 서열 구성을 복원합니다.
- `--init-from`은 모델 구성과 가중치만 가져와 새 코퍼스와 새 최적화기로 학습을 시작합니다.

### 주요 학습 옵션

- **모델 구성**: `--width`, `--heads`, `--kv-heads`, `--layers`, `--patch-size`, `--entropy-threshold`, `--patch-positions`, `--decoder-window 64`, `--hash-buckets`
- **학습 제어**: `--batch-size`, `--train-window prefix|rotate`, `--loop-loss-aggregation arithmetic|geometric`, `--skip-test`
- **최적화기**: 기본 AdamW 외에 `--lr 0.003 --ranger`(PyTorch RAdam + Lookahead + 기울기 방향 기반 학습률 적응, `--ranger-min-lr`로 하한 지정) 지원

## 세그먼트(Segment) 체인 확장과 번들 추론

세그먼트 수와 실행 순서는 현재 CLI의 `--dna-count 1|2|4|8`, `--dna-order fixed|variable` 플래그로 지정합니다. 모든 세그먼트는 바이트 인코더와 디코더를 공유합니다.

```powershell
python -m genseed --dna-count 2 --dna-order variable --steps 100 --checkpoint seg2.pt
python -m genseed --init-from seg2.pt --dna-count 4 --dna-order fixed --steps 100 --checkpoint seg4.pt
```

`--init-from`으로 체인을 확장하면 기존 세그먼트와 공유 가중치는 동결되며, 새 세그먼트의 출력 연결 계수는 0에서 시작해 확장 직후의 예측 분포를 그대로 보존합니다.

확장된 체크포인트는 추론 번들로 내보내 기본 가중치(`core.pt`)와 추가 세그먼트 파일을 분리할 수 있습니다.

```powershell
python -m genseed.bundle grown.pt ./local-model
python -m genseed.generate ./local-model --prompt "봄이 되면 "
python -m genseed.generate ./local-model --dna-count 2 --prompt "봄이 되면 "
python -m genseed.generate ./local-model --weight-budget-mib 3.5 --prompt "봄이 되면 "
```

단일 체크포인트에서 직접 생성할 수도 있습니다(기본값은 UTF-8 유효성을 보장하는 그리디 선택이며 `--temperature`, `--top-k`, `--seed`, `--raw-bytes` 지원).

```powershell
python -m genseed.generate run.pt --prompt "봄이 되면 " --bytes 48 --temperature 0.8 --top-k 20 --seed 7
```

## 문서 안내

- [아키텍처 개요](docs/ARCHITECTURE.md): 전체 데이터 흐름, 패칭, 라우팅, 기억 모듈, 번들 로딩 구조
- [메인 블록 옵션](docs/MAIN_BLOCK_OPTIONS.md): GQA, 레이어 루핑, 모의 양자화, 순환 기억 블록 레퍼런스
- [예측 엔트로피 패칭 옵션](docs/PREDICTIVE_PATCH_OPTIONS.md): 전역/상대 엔트로피 경계, 예측기 모델, UTF-8 경계 정렬
- [어텐션 대체 후보 검토](docs/ATTENTION_REVIEW.md): SDPA, GQA, 슬라이딩 윈도, 선형 어텐션, SSM/RG-LRU 비교
- [한국어 코퍼스 실험 기록](docs/EXPERIMENTS.md): 학습률, 모델 폭, 디코더 로컬 어텐션, 추가 학습 정량 결과
- [세그먼트 체인 수와 순서 비교](docs/SEGMENT_CHAIN_COMPARISON.md): 1·2·4·8 세그먼트 체인 대조 및 예측 보존 1→2 확장 실험

## 라이선스

이 프로젝트는 **MIT + No Capture License (MITNC-1.1)**(`SPDX-License-Identifier: LicenseRef-MITNC-1.1`, Source-Available)를 따릅니다. 자세한 내용은 [LICENSE](LICENSE)를 참고하세요.
