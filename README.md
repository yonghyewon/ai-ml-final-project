# 3D 관절 좌표를 이용한 운동 동작 분류

스쿼트, 포워드 런지, 스탠딩 사이드 크런치를 분류한다. 1초 구간별로 세 동작의 확률을 구한 뒤, 평균 확률이 가장 높은 동작을 영상 한 편의 예측값으로 사용했다.

- **학습부터 재현**하려면 1 → 2 → 3 순서로 실행한다.
- **제출 모델로 바로 테스트**하려면 1번 설치 후 3번의 `--saved` 명령만 실행한다.
- **저장된 결과만 확인**하려면 압축을 풀고 `data/output/demo.html`을 브라우저에서 연다. Python 설치가 필요 없다.

## 1. Python 버전과 설치 명령

Python 3.12(64비트)를 사용했다. **Code → Download ZIP**으로 내려받아 압축을 푼다. `README.md`와 `requirements.txt`가 있는 폴더에서 터미널을 열고 Python 3.12 가상환경에서 실행한다.

```bash
python --version
python -m pip install -r requirements.txt
```

<details>
<summary>VS Code에서 처음 가상환경을 만드는 경우</summary>

Python 3.12와 VS Code의 Python 확장을 설치한다. 프로젝트 폴더를 열고 **보기 → 명령 팔레트 → Python: Create Environment → Venv → Python 3.12**를 선택한다. 환경 이름은 `.venv`로 둔다. 새 터미널에서 위 명령을 실행한다.

</details>

## 2. 학습 명령

**재실행 순서**　p1_2 → p2 → p3 → p4

p1은 영상에서 MediaPipe로 관절 33개의 3D 좌표를 추출하는 단계다. 저장소에 키포인트와 라벨이 있으므로 p1_2부터 실행한다.

```bash
python scripts/p1_2_post_processing.py
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
```

| 단계 | 처리 내용 | 저장 위치 |
|---|---|---|
| [p1](scripts/p1_create_raw_keypoints.py) | 새 영상 1편에서 키포인트 추출. 기본 실험에서는 생략 | `data/output/new_keypoints.npz` |
| [p1_2](scripts/p1_2_post_processing.py) | 개발 영상 27편의 좌표와 라벨을 연결하고 y축 방향 변환 | `data/output/processed.npz` |
| [p2](scripts/p2_create_dataset.py) | 학습 21편, 검증 6편을 각각 30프레임씩 15프레임 간격으로 분할 | `data/output/train.npz`, `val.npz` |
| [p3](scripts/p3_train_mlp.py) | MLP와 1D CNN 학습 및 검증 | [검증 결과](data/output/validation.csv), `data/output/`의 A·D·K7 가중치 |
| [p4](scripts/p4_predict.py) | 테스트 12편의 동작 예측, 혼동 행렬과 3D 화면 생성 | `data/output/`의 CSV와 `demo.html` |

p2에서 학습 80구간, 검증 20구간이 생성된다. p3에서는 후보 14개와 대조군 1개를 각각 시드 42, 7, 2026으로 학습한다. 재학습한 가중치는 `data/output/`에 저장되며 제출 모델 [checkpoints/K7.pt](checkpoints/K7.pt)는 그대로 유지된다.

## 3. 데모 실행 방법

**2번에서 학습한 A·D·K7을 비교할 때**

```bash
python scripts/p4_predict.py --trained --compare
```

**학습을 생략하고 제출한 K7으로 바로 평가할 때**

```bash
python scripts/p4_predict.py --saved
```

둘 중 하나를 실행한 뒤 **`data/output/demo.html`**을 연다. 첫 장면 T03의 7~8초에서 실제 동작은 스탠딩 사이드 크런치이고 예측은 포워드 런지다. **다음 오답 구간**을 누르면 틀린 장면을 차례로 볼 수 있다.

<details>
<summary>노트북으로 실행하는 경우</summary>

VS Code에서 Jupyter 확장을 설치한 뒤 노트북 오른쪽 위의 **커널 선택**에서 1번에 사용한 Python 환경을 고른다.

- [Experiments.ipynb](scripts/Experiments.ipynb)에서 **모두 실행**을 누르면 p3의 15개 설정과 추가 실험 E01·V7을 포함한 [17개 설정](data/output/all_experiments.csv)의 결과와 그래프를 확인할 수 있다.
- [Demo_and_Training.ipynb](scripts/Demo_and_Training.ipynb)는 기본값 `MODE = "데모"`로 첫 번째 코드 셀만 실행하면 된다.

</details>

<details>
<summary>새 영상으로 테스트하는 경우</summary>

한 사람의 전신이 1초 이상 보이는 영상 한 편을 본인 컴퓨터의 `data/raw_videos/new.mp4`에 둔다. 추가 패키지는 처음 한 번만 설치한다.

```bash
python -m pip install -r requirements-video.txt
python scripts/p4_predict.py --saved --video "data/raw_videos/new.mp4"
```

p4가 p1을 호출해 좌표를 추출한다. 결과는 `data/output/new.html`에 저장되고 기존 테스트 점수에는 반영되지 않는다. 새 영상과 결과는 로컬에만 보관한다.

</details>

## 4. 결과 요약

[학습·검증 자료와 출처](data/raw_keypoints/labels.csv) · [테스트 라벨](data/test_keypoints/labels.csv) · [모델별 점수](data/output/experiments_scores.csv) · [혼동 행렬](data/output/experiments_confusion.csv)

| 모델 | 검증 정답 | 평균 검증 NLL | 테스트 정답 | 정확도 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| A · 기본 MLP | 5/6 | 0.444 | 7/12 | 58.3% | 0.478 |
| D · 관절 관계 MLP | 6/6 | 0.206 | 9/12 | 75.0% | 0.709 |
| **K7 · 1D CNN** | **6/6** | **0.116** | **10/12** | **83.3%** | **0.822** |

정답 수와 테스트 점수는 시드 42 기준이다. 검증 정답 수가 같은 초기 후보 중 세 시드의 평균 검증 손실이 가장 낮은 K7을 선택했다. K7은 좌우 발목 높이 차, 같은 쪽 팔꿈치와 무릎 사이 거리 등 12개 특징을 30프레임씩 입력받는다.

K7이 틀린 두 편은 모두 측면 크런치였고, 두 편 모두 런지로 예측했다. 오답을 확인한 뒤 가장 확신한 한 구간으로 영상 전체를 판정한 E02는 같은 12편을 모두 맞혔다. 구간 오답은 126개 중 38개로 그대로여서 기본 결과는 평균 판정의 **10/12편**으로 기록했다.

실행 환경은 Linux x86-64, Python 3.12.16, PyTorch 2.6.0 CPU다. 운영체제와 라이브러리 버전에 따라 재학습 수치는 달라질 수 있다.
