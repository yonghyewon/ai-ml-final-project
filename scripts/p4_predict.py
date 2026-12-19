"""K7을 평가하고 점수표, 3D 재생과 새 영상 평가가 가능한 HTML 및 ZIP을 저장한다."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.visualize import scene, write_html, open_viewer

from scripts.p1_2_post_processing import CLASSES, ROOT, RUN, load_test, read_group, up
from scripts.p2_create_dataset import raw_input, relation_input
from scripts.p3_train_mlp import CNN, ActionMLP


def load_model(path):
    if not path.is_file():
        raise FileNotFoundError(f"{path.name} 없음. 저장 모델을 쓰거나 p3 학습을 먼저 실행하세요.")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if ck["classes"] != CLASSES:
        raise ValueError("체크포인트의 클래스 순서를 확인하세요.")
    if "kernel" in ck:
        net = CNN(ck["channels"], ck["kernel"], ck["width"])
    else:
        net = ActionMLP(input_size=ck["input_size"])
    net.load_state_dict(ck["state"])
    return net.eval()


def nll(y, p):
    return float(-np.log(p[np.arange(len(y)), y].clip(1e-9, 1)).mean())


@torch.inference_mode()
def predict(model, x):
    return model(torch.from_numpy(x.astype("float32"))).softmax(1).numpy()


def metrics(y, p):
    y = np.array(y)
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (y, p.argmax(1)), 1)
    f1 = 2 * cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1))
    return {
        "correct": int(cm.trace()),
        "n": len(y),
        "acc": float(cm.trace() / len(y)),
        "macro_f1": float(f1.mean()),
        "cm": cm.tolist(),
        "nll": nll(y, p),
    }


def test_probs(net, points, transform):
    net.eval()
    return [predict(net, transform(v)) for v in points.values()]


def peak(q):
    return q[q.max(axis=1).argmax()]


def without_peak(q):
    j = q.max(axis=1).argmax()
    return peak(np.delete(q, j, axis=0))


def score_test(y, probs):
    # 영상마다 구간 수가 다르므로 한 영상 안에서만 평균을 냄.
    videos = np.stack([p.mean(0) for p in probs])
    targets = np.repeat(y, [len(p) for p in probs])
    return {"video": metrics(y, videos), "window": metrics(targets, np.concatenate(probs))}


def compare_rules(y, probs):
    # E02는 기존 오답을 보고 추가로 비교한 판정 방식임.
    return {
        name: metrics(y, np.stack([fn(q) for q in probs]))
        for name, fn in [
            ("평균", lambda q: q.mean(0)),
            ("E02", peak),
            ("최고 구간 제외", without_peak),
        ]
    }


def save_scores(tag, scores, rules):
    out = RUN
    out.mkdir(exist_ok=True)
    rows, matrices = [], []

    def add(model, rule, unit, result):
        rows.append(
            [
                model,
                rule,
                unit,
                result["correct"],
                result["n"],
                result["n"] - result["correct"],
                result["acc"],
                result["macro_f1"],
            ]
        )
        for idx, counts in enumerate(result["cm"]):
            matrices.append([model, rule, unit, CLASSES[idx], *counts])

    for model, result in scores.items():
        add(model, "평균", "영상", result["video"])
        add(model, "구간별", "1초 구간", result["window"])
    for name in ("E02", "최고 구간 제외"):
        add("K7", name, "영상", rules[name])
    df = pd.DataFrame(
        rows, columns=["모델", "판정", "단위", "정답", "전체", "오답", "정확도", "Macro F1"]
    )
    cm = pd.DataFrame(matrices, columns=["모델", "판정", "단위", "실제 동작", *CLASSES])
    df.to_csv(out / f"{tag}_scores.csv", index=False, encoding="utf-8-sig")
    cm.to_csv(out / f"{tag}_confusion.csv", index=False, encoding="utf-8-sig")
    print(f"결과 저장 · data/output/{tag}_scores.csv · data/output/{tag}_confusion.csv")
    return df


def export_viewer(model, source, dev_meta, dev_raw, test_meta, test_points, probabilities):
    """실험 노트북과 데모가 같은 렌더러를 쓴다. 화면에는 학습 영상이 들어가지 않는다."""
    scenes = {}
    for row, q in zip(test_meta.itertuples(), probabilities, strict=True):
        scenes[row.source_id] = scene(test_points[row.source_id], q, "test", row.class_id)
    for row in dev_meta[dev_meta.subset == "val"].itertuples():
        pose = up(dev_raw[row.source_id])
        q = predict(model, relation_input(pose))
        scenes[row.source_id] = scene(pose, q, "val", row.class_id)
    return write_html(RUN / "demo.html", scenes, CLASSES, source, model)


def classify_motion(model, raw, label=None):
    """추가 영상과 좌표 파일을 같은 K7 입력으로 바꾼다."""
    if raw.ndim != 3 or raw.shape[1:] != (33, 3) or not np.isfinite(raw).all():
        raise ValueError("새 입력에는 (프레임, 33, 3) 크기의 관절 좌표가 필요합니다.")
    v = up(raw)
    q = predict(model, relation_input(v))
    return scene(v, q, "new", label)


def launch(page, model, *, notebook=False):
    """로컬 실행은 Python으로, 저장 HTML은 같은 가중치를 넣은 브라우저에서 판정한다."""
    from scripts.p1_create_raw_keypoints import extract

    def analyze(video):
        raw, offset = extract(video, with_offset=True)
        result = classify_motion(model, raw)
        result["offset"] = offset
        return result

    return open_viewer(page, analyze, notebook=notebook)


def evaluate(trained=False, compare=False, *, display=None):
    torch.set_num_threads(1)
    folder = RUN if trained else ROOT / "checkpoints"
    model = load_model(folder / "K7.pt")
    dev_meta, raw = read_group("train")
    test_meta, points = load_test(raw)
    prob = test_probs(model, points, relation_input)
    y = test_meta.class_id.to_numpy(dtype=int)
    scores = {}
    if compare:
        for name, fn in [("A", raw_input), ("D", relation_input)]:
            other = load_model(RUN / f"{name}.pt")
            scores[name] = score_test(y, test_probs(other, points, fn))
    scores["K7"] = score_test(y, prob)
    rules = compare_rules(y, prob)
    table = save_scores("experiments" if compare else "k7", scores, rules)
    cm = pd.DataFrame(scores["K7"]["video"]["cm"], index=CLASSES, columns=CLASSES)
    print(table.to_string(index=False, float_format=lambda n: f"{n:.4f}"))
    print("영상 혼동 행렬 · 행은 정답, 열은 예측")
    print(cm)
    file = export_viewer(
        model, "data/output/K7.pt" if trained else "checkpoints/K7.pt", dev_meta, raw, test_meta, points, prob
    )
    if display:
        launch(file, model, notebook=display == "notebook")
    return file


def new_motion(video=None, keypoints=None, label=None, trained=False):
    """독립적인 한 편의 예측. 입력과 정답은 기존 테스트 통계에 합치지 않는다."""
    from scripts.p1_create_raw_keypoints import main as extract

    if (video is None) == (keypoints is None):
        raise ValueError("동영상 또는 p1에서 저장한 좌표 중 하나를 지정하세요.")
    if label not in (None, 0, 1, 2):
        raise ValueError("라벨은 0, 1, 2 중 하나입니다.")
    torch.set_num_threads(1)
    source = "data/output/K7.pt" if trained else "checkpoints/K7.pt"
    model = load_model(ROOT / source)
    if video is not None:
        v = extract(video)
    elif Path(keypoints).suffix.lower() == ".npy":
        v = np.load(keypoints, allow_pickle=False).astype("float32")
    else:
        with np.load(keypoints, allow_pickle=False) as data:
            v = data["NEW"].astype("float32")
    result = classify_motion(model, v, label)
    p = np.asarray(result["mean"])
    print("새 영상 예측", CLASSES[p.argmax()], f"{p.max():.1%}")
    return write_html(RUN / "new.html", {"NEW": result}, CLASSES, source, model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--trained", action="store_true", help="이번에 학습한 data/output/K7.pt 사용")
    models.add_argument("--saved", action="store_true", help="기본값인 제출 모델 checkpoints/K7.pt 사용")
    parser.add_argument("--compare", action="store_true", help="p3에서 다시 학습한 A, D도 비교")
    new = parser.add_mutually_exclusive_group()
    new.add_argument("--video", type=Path, help="새 동영상 경로")
    new.add_argument("--keypoints", type=Path, help="영상별 .npy 또는 p1이 저장한 .npz 경로")
    parser.add_argument(
        "--label", type=int, choices=range(3), help="선택. 0 스쿼트, 1 런지, 2 크런치"
    )
    parser.add_argument("--export-only", action="store_true", help="브라우저를 열지 않고 결과를 저장한다. 기본 평가 시 demo.html과 demo.zip을 함께 만든다.")
    args = parser.parse_args()
    if args.video or args.keypoints:
        if args.compare:
            parser.error("새 입력에는 --compare를 사용하지 않습니다.")
        new_motion(args.video, args.keypoints, args.label, args.trained)
    else:
        if args.label is not None:
            parser.error("--label은 새 입력의 정답에만 사용합니다.")
        if args.compare and not args.trained:
            parser.error("A, D, K7 재학습 결과는 --trained --compare로 비교하세요.")
        evaluate(args.trained, args.compare, display=None if args.export_only else "browser")
