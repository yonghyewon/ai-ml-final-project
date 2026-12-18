"""관절 좌표와 확률을 HTML 한 파일에 넣는다. 재생에 별도 서버가 필요 없다."""

import json
from pathlib import Path

import numpy as np


def scene(v, q, group, target):
    # 30프레임 창으로 판정한 범위까지만 보여 준다.
    n = 30 + 15 * (len(q) - 1)
    if not len(q) or n > len(v) or q.shape[1] != 3:
        raise ValueError("포즈와 구간 예측 개수가 다릅니다.")
    v = v[:n]
    # 귀의 중점과 팔다리만 표시한다. 추론에는 원래 33개 지점에서 계산한 특징을 사용했다.
    head = v[:, [7, 8]].mean(1, keepdims=True)
    joints = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]
    pose = np.concatenate([head, v[:, joints]], axis=1)
    pose[:, :, 1] -= pose[:, [13, 14], 1].min(1, keepdims=True)
    return {
        "group": group,
        "y": None if target is None else int(target),
        "pose": pose.astype(float).round(4).tolist(),
        "k": q.tolist(),
        "mean": q.mean(0).tolist(),
        "top": q[q.max(1).argmax()].tolist(),
    }


def write_html(target, scenes, classes, source):
    template = Path(__file__).with_name("viewer.html.in").read_text(encoding="utf-8")
    payload = {"scenes": scenes, "classes": classes, "source": source}
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = template.replace("__MOTION_DATA__", data.replace("<", r"\u003c"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding="utf-8")
    print("3D 화면 · 브라우저에서 열기 →", target)
    return target


def show_in_notebook(path):
    import html

    from IPython import get_ipython
    from IPython.display import FileLink, display

    # 터미널은 HTML을 출력하지 않고 파일 경로만 사용한다.
    if getattr(get_ipython(), "kernel", None) is None:
        return
    print("화면이 보이지 않으면 폴더에서 HTML 파일을 직접 열어 주세요.")
    display(FileLink("data/output/" + path.name))
    src = html.escape(path.read_text(encoding="utf-8"), quote=True)
    frame = (
        f'<iframe title="운동 동작 분류" sandbox="allow-scripts" '
        f'style="border:0;width:100%;height:940px" srcdoc="{src}"></iframe>'
    )
    display({"text/html": frame, "text/plain": "3D 화면 · data/output/" + path.name}, raw=True)
