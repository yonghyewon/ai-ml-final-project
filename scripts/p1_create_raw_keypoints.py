"""선택 사항. 내 컴퓨터에 있는 새 영상 한 편을 MediaPipe 3D 좌표로 변환한다."""

import argparse
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "data" / "output" / "new_keypoints.npz"


def extract(video, *, with_offset=False):
    path = Path(video).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"동영상 파일을 찾을 수 없습니다. {path}")
    try:
        import cv2
        import mediapipe as mp
    except ImportError as e:
        raise ImportError(
            "새 영상에만 python -m pip install -r requirements.txt 가 필요합니다."
        ) from e
    cap = cv2.VideoCapture(str(path))
    # 휴대폰의 세로 촬영 정보를 반영한 프레임을 읽는다.
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    coords, valid = [], []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError("동영상을 읽을 수 없습니다. H.264 MP4로 변환해서 다시 실행하세요.")
        with mp.solutions.pose.Pose(
            model_complexity=1, smooth_landmarks=True, enable_segmentation=False
        ) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.process(rgb).pose_world_landmarks
                if result is not None:
                    valid.append(len(coords))
                    coords.append([[lm.x, lm.y, lm.z] for lm in result.landmark])
                else:
                    coords.append(np.full((33, 3), np.nan))
    finally:
        cap.release()
    if len(valid) < 2:
        raise ValueError(
            "전신을 검출하지 못했습니다. 몸 전체가 보이는 한 사람의 영상을 사용하세요."
        )
    # 양 끝의 미검출 부분은 제외하고, 중간에 긴 공백이 있으면 이어 붙이지 않는다.
    if (np.diff(valid).max() - 1) / fps > 0.2:
        raise ValueError(
            "0.2초 넘게 관절이 보이지 않는 부분이 있습니다. 가림이 적은 구간으로 잘라 주세요."
        )
    raw = np.asarray(coords, dtype=np.float32)[valid].reshape(len(valid), 99)
    times = (np.array(valid) - valid[0]) / fps
    n = int(np.floor((valid[-1] - valid[0] + 1) * 30 / fps + 1e-6))
    if n < 30:
        raise ValueError("전신이 보이는 구간이 1초 미만입니다.")
    target = np.arange(n) / 30
    x = np.column_stack([np.interp(target, times, col) for col in raw.T])
    pose = x.astype("float32").reshape(-1, 33, 3)
    # 시작에 사람이 안 잡히면 첫 검출 시점부터 원본과 3D를 맞춘다.
    return (pose, valid[0] / fps) if with_offset else pose


def main(video):
    pose = extract(video)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # 자료 폴더의 좌표와 동일하게 y축 변환 전 상태로 보관한다.
    np.savez_compressed(OUT, NEW=pose)
    print("새 영상 · 30 fps", pose.shape, "→ data/output/new_keypoints.npz")
    return pose


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="MP4 또는 MOV의 경로")
    main(parser.parse_args().video)
