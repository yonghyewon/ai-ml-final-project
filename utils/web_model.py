"""저장 HTML에 K7 가중치와 MediaPipe 웹 실행 파일을 넣는다."""

import base64
import gzip
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

HERE = Path(__file__).parent
VISION = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/"
POSE = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/"
FILES = {
    "vision_bundle.mjs": (VISION, "40f4123dfcd75cfa58add046919cc6f52fde66f009ff582997c09ba54c6ba27c"),
    "vision_wasm_internal.js": (VISION + "wasm/", "4a97e2520ba506c680ecd6ba6acfb146888afa0e2746d57f205352bc6ebb82eb"),
    "vision_wasm_internal.wasm": (VISION + "wasm/", "f00ec4731faa23b3e714d00e88d4d10e2df5c0a427d3a2b4ae6e3526fdd14ef7"),
    "pose_landmarker_full.task": (POSE, "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"),
}


def k7_layers(model):
    """현재 평가한 모델의 두 Conv1d와 마지막 Linear 층만 전달한다."""
    layers = [model.network[i] for i in (0, 2, 6)]
    if [tuple(m.weight.shape) for m in layers] != [(32, 12, 7), (32, 32, 7), (3, 32)]:
        raise ValueError("HTML의 새 영상 평가는 K7의 12개 특징과 길이 7인 필터를 사용합니다.")
    return [
        {"weight": m.weight.detach().cpu().tolist(), "bias": m.bias.detach().cpu().tolist()}
        for m in layers
    ]


def cached_files(folder):
    # 함께 제출한 HTML과 ZIP에서 라이브러리만 재사용한다. 이전 점수나 가중치는 읽지 않는다.
    for name in ("demo.html", "demo.zip"):
        path = folder / name
        if not path.exists():
            continue
        try:
            if path.suffix == ".zip":
                with ZipFile(path) as z:
                    page = z.read("demo.html")
            else:
                page = path.read_bytes()
            block = page.partition(b'id="poseAssets">')[2].partition(b"</script>")[0]
            if block:
                data = json.loads(block)
                if isinstance(data, dict):
                    return data
        except (OSError, ValueError, KeyError, BadZipFile):
            continue
    return {}


def pose_assets(folder):
    old = cached_files(folder)
    assets = {}
    for name, (url, checksum) in FILES.items():
        if name in old:
            try:
                raw = gzip.decompress(base64.b64decode(old[name], validate=True))
                if hashlib.sha256(raw).hexdigest() == checksum:
                    assets[name] = old[name]
                    continue
            except (ValueError, OSError, EOFError, TypeError):
                pass
        # 생성 결과를 모두 지우고 다시 만들 때만 공식 배포 파일을 받는다.
        print("브라우저용 MediaPipe 준비 ·", name, flush=True)
        with urlopen(url + name, timeout=45) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f"{name} 파일이 지정된 버전과 다릅니다.")
        assets[name] = base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode()
    return json.dumps(assets, separators=(",", ":"))


def browser_files(folder):
    assets = pose_assets(folder)
    js = (HERE / "browser_k7.js").read_text(encoding="utf-8")
    notice = (HERE / "MEDIAPIPE_NOTICE.txt").read_text(encoding="utf-8")
    return f"""<script type="application/json" id="poseAssets">{assets}</script>
<script type="text/plain" id="mediaPipeLicense">{notice}</script>
<script>{js}</script>"""
