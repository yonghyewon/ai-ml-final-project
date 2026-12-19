"""실험 노트북, p4, 저장한 HTML이 한 뷰어를 사용한다."""

import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import webbrowser
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from scripts.p2_create_dataset import relations
from utils.web_model import k7_layers, browser_files


def display_pose(v):
    head = v[:, [7, 8]].mean(1, keepdims=True)
    joints = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]
    pose = np.concatenate([head, v[:, joints]], axis=1)
    pose[:, :, 1] -= pose[:, [13, 14], 1].min(1, keepdims=True)
    return pose.astype(float).round(4).tolist()


def scene(v, q, group, target):
    # 마지막 1초 구간이 끝나는 프레임까지만 재생한다.
    n = 30 + 15 * (len(q) - 1)
    if not len(q) or n > len(v) or q.shape[1] != 3:
        raise ValueError("포즈와 구간 예측 개수가 다릅니다.")
    v = v[:n]
    # p2의 12개 특징에서 팔꿈치–무릎 최솟값, 무릎 간 거리, 무릎과 발목 높이 차.
    # 화면 회전이나 표시용 좌표 반올림이 측정값을 바꾸지 않도록 mm로 저장한다.
    mm = np.rint(relations(v)[:, [9, 4, 1, 2]] * 1000).astype(int)
    return {
        "group": group,
        "y": None if target is None else int(target),
        "pose": display_pose(v),
        "mm": mm.tolist(),
        "k": q.tolist(),
        "mean": q.mean(0).tolist(),
        "top": q[q.max(1).argmax()].tolist(),
    }


def render_html(payload, browser=""):
    template = Path(__file__).with_name("viewer.html.in").read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = template.replace("__BROWSER_FILES__", browser)
    return template.replace("__MOTION_DATA__", data.replace("<", r"\u003c"))


def write_html(target, scenes, classes, source, model):
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"scenes": scenes, "classes": classes, "source": source, "model": k7_layers(model)}
    page = render_html(payload, browser_files(target.parent))
    target.write_bytes(page.encode("utf-8"))
    print("3D 결과 저장 →", target)
    # 기본 결과만 압축한다. 새로 고른 영상이나 개인별 평가 파일은 넣지 않는다.
    if target.name == "demo.html" and "NEW" not in scenes:
        archive = target.with_suffix(".zip")
        with ZipFile(archive, "w") as z:
            z.writestr(ZipInfo(target.name), target.read_bytes(), compress_type=ZIP_DEFLATED)
        print("HTML 압축 파일 →", archive)
    return target


def preview_poses(frames, labels):
    """학습 전 좌표 확인과 검증 구간 비교에도 같은 3D 관절을 그린다."""
    from IPython.display import HTML, display

    data = {"preview": display_pose(np.stack(frames)), "labels": labels}
    src = html.escape(render_html(data), quote=True)
    display(HTML(f'<iframe sandbox="allow-scripts" title="관절 좌표 확인" '
                 f'style="width:100%;height:330px;border:0" srcdoc="{src}"></iframe>'))


class ViewerHandler(BaseHTTPRequestHandler):
    """현재 결과 한 페이지와 로컬 영상 판정만 제공한다."""

    def log_message(self, *args):
        pass

    def send_bytes(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; connect-src 'self'; media-src blob:; "
                         "style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                         "base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, obj, status=200):
        data = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()
        self.send_bytes(data, "application/json", status)

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.send_error(403)
        if self.path != "/":
            return self.send_error(404)
        self.send_bytes(self.server.page, "text/html; charset=utf-8")

    def do_POST(self):
        if (self.headers.get("Host") != self.server.host
                or self.headers.get("Origin") != "http://" + self.server.host
                or self.headers.get("X-Local-Video") != "1"
                or self.path not in ("/predict/mov", "/predict/mp4")):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.send_error(400)
        if not 0 < length <= 512 * 1024**2:
            return self.send_json({"error": "512MB 이하의 영상을 선택하세요."}, 413)
        if not self.server.busy.acquire(False):
            return self.send_json({"error": "앞선 영상 평가가 끝난 뒤 다시 실행하세요."}, 409)
        try:
            # 파일명과 경로는 받지 않는다. 임시 영상은 성공과 실패 모두 삭제한다.
            with TemporaryDirectory(prefix="motion_") as tmp:
                path = Path(tmp) / ("input." + self.path.split("/")[-1])
                with path.open("wb") as f:
                    while length:
                        part = self.rfile.read(min(length, 1024**2))
                        if not part:
                            raise ValueError("영상을 끝까지 읽지 못했습니다.")
                        f.write(part)
                        length -= len(part)
                result = self.server.analyze(path)
            self.send_json(result)
        except (ValueError, ImportError) as exc:
            self.send_json({"error": str(exc)}, 422)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            print("영상 평가 오류", exc)
            self.send_json({"error": "H.264 형식의 MP4로 변환한 뒤 다시 시도하세요."}, 422)
        finally:
            self.server.busy.release()


_notebook_server = None


def open_viewer(page, analyze, *, notebook=False):
    """터미널은 Ctrl+C로 종료하고 노트북은 마지막 셀을 다시 실행하면 갱신한다."""
    global _notebook_server
    if notebook and _notebook_server is not None:
        _notebook_server.shutdown()
        _notebook_server.server_close()
        _notebook_server = None

    server = ThreadingHTTPServer(("127.0.0.1", 0), ViewerHandler)
    server.host = f"127.0.0.1:{server.server_port}"
    server.page = page.read_bytes().replace(b'data-local="0"', b'data-local="1"', 1)
    server.analyze = analyze
    server.busy = threading.Lock()
    url = "http://" + server.host + "/"
    print("운동 동작 분류 →", url, flush=True)
    if notebook:
        from IPython.display import HTML, IFrame, display

        _notebook_server = server
        threading.Thread(target=server.serve_forever, daemon=True).start()
        display(HTML(f'<a href="{url}" target="_blank" rel="noopener">새 창에서 운동 동작 분류 열기</a>'))
        display(IFrame(url, width="100%", height=590))
        return url

    print("화면을 사용하는 동안 터미널을 유지하세요. 종료는 Ctrl+C입니다.", flush=True)
    try:
        threading.Timer(0.2, webbrowser.open, args=(url,)).start()
        server.serve_forever()
    except KeyboardInterrupt:
        print("영상 평가를 종료했습니다.")
    finally:
        server.server_close()
