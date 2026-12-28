import base64
import json
import os
import ssl
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay",
)

import cv2
cv2.setNumThreads(2)
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from ultralytics import YOLO

FRAME_WIDTH = 2048
FRAME_HEIGHT = 1536
STREAM_WIDTH = 1024
STREAM_HEIGHT = 768
TARGET_FPS = 30
DEVICE_INDEX = 0

CONFIG_PATH = Path(__file__).parent / "roi_config.json"
MODEL_DIR = Path(__file__).parent / "model" / "content" / "runs" / "shrimp_v1" / "weights" / "best_openvino_model"
DATASET_IMG_DIR = Path(__file__).parent / "dataset" / "images"
DATASET_LBL_DIR = Path(__file__).parent / "dataset" / "labels"
DATASET_IMG_DIR.mkdir(parents=True, exist_ok=True)
DATASET_LBL_DIR.mkdir(parents=True, exist_ok=True)
classes_file = Path(__file__).parent / "dataset" / "classes.txt"
if not classes_file.exists():
    classes_file.write_text("shrimp\n", encoding="utf-8")

DEFAULT_CONFIG = {
    "tank_polygon": [
        [240, 420],
        [1800, 420],
        [1820, 1400],
        [220, 1400],
    ],
    "filter_box": [620, 60, 1020, 320],
    "hsv_s_min": 80,
    "hsv_v_min": 50,
    "min_area": 20,
    "lab_a_min": 142,
    "top_hat_min": 18,
    "show_mask": False,
    "detector_mode": "yolo",
    "yolo_conf": 0.35,
    "infer_interval": 1.5,
    "max_area": 4500,
    "flow_warn_threshold": 4.0,
    "camera_source": str(DEVICE_INDEX),
}


def load_config() -> dict:
    if CONFIG_PATH.exists():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            return {**DEFAULT_CONFIG, **data}
        except Exception:
            pass
    return dict(DEFAULT_CONFIG)


def save_config(cfg: dict) -> None:
    CONFIG_PATH.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )


class ConfigUpdate(BaseModel):
    tank_polygon: list[list[int]] | None = None
    filter_box: list[int] | None = None
    hsv_s_min: int | None = None
    hsv_v_min: int | None = None
    min_area: int | None = None
    max_area: int | None = None
    flow_warn_threshold: float | None = None
    lab_a_min: int | None = None
    top_hat_min: int | None = None
    show_mask: bool | None = None
    detector_mode: str | None = None
    yolo_conf: float | None = None
    infer_interval: float | None = None
    camera_source: str | None = None


class HttpMjpegCapture:
    """Zero-buffer HTTP/HTTPS MJPEG reader that always keeps only the latest complete JPEG."""

    def __init__(self, url: str, timeout: float = 5.0) -> None:
        self.url = url
        self.timeout = timeout
        self.resp = None
        self.buf = bytearray()
        self.opened = False
        self._open()

    def _open(self) -> None:
        parsed = urllib.parse.urlsplit(self.url)
        clean_url = self.url
        headers: dict[str, str] = {}
        if parsed.username is not None:
            user = urllib.parse.unquote(parsed.username)
            pwd = urllib.parse.unquote(parsed.password or "")
            token = base64.b64encode(f"{user}:{pwd}".encode("utf-8")).decode("ascii")
            headers["Authorization"] = f"Basic {token}"
            netloc = parsed.hostname or ""
            if parsed.port:
                netloc = f"{netloc}:{parsed.port}"
            clean_url = urllib.parse.urlunsplit(
                (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
            )
        req = urllib.request.Request(clean_url, headers=headers)
        ctx = None
        if parsed.scheme.lower() == "https":
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        self.resp = urllib.request.urlopen(req, timeout=self.timeout, context=ctx)
        self.opened = True

    def isOpened(self) -> bool:
        return self.opened and self.resp is not None

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.isOpened():
            return False, None
        deadline = time.monotonic() + self.timeout
        try:
            while time.monotonic() < deadline:
                chunk = self.resp.read(16384)
                if not chunk:
                    return False, None
                self.buf.extend(chunk)
                if len(self.buf) > 4 * 1024 * 1024:
                    # Drop stale bytes if stream is malformed
                    del self.buf[:-262144]

                last_jpeg: bytes | None = None
                while True:
                    start = self.buf.find(b"\xff\xd8")
                    if start == -1:
                        break
                    end = self.buf.find(b"\xff\xd9", start + 2)
                    if end == -1:
                        if start > 0:
                            del self.buf[:start]
                        break
                    last_jpeg = bytes(self.buf[start : end + 2])
                    del self.buf[: end + 2]

                if last_jpeg is not None:
                    arr = np.frombuffer(last_jpeg, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is not None:
                        return True, img
            return False, None
        except Exception:
            return False, None

    def release(self) -> None:
        self.opened = False
        if self.resp is not None:
            try:
                self.resp.close()
            except Exception:
                pass
            self.resp = None
        self.buf.clear()


class VisionMonitor:
    def __init__(self, src: int | str | None = None) -> None:
        self.cfg = load_config()
        default_src = DEVICE_INDEX if src is None else src
        initial_source = str(self.cfg.get("camera_source", default_src)).strip() or str(DEVICE_INDEX)

        self.cap_lock = threading.Lock()
        self.cap: cv2.VideoCapture | HttpMjpegCapture | None = None
        self.active_source = ""
        self.pending_source: str | None = initial_source
        self.camera_status = "CONNECTING"
        self.camera_error = ""

        self.lock = threading.Lock()
        self.jpeg_cond = threading.Condition()
        self.jpeg_seq: int = 0
        self.raw_frame: np.ndarray | None = None
        self.latest_jpeg: bytes | None = None
        self.latest_yolo_lines: list[str] = []
        self.latest_boxes: list[tuple[int, int, int, int, float]] = []
        self.latest_boxes_use_yolo: bool = True
        self.latest_red_mask: np.ndarray | None = None
        self.infer_ms: float = 0.0
        self.stream_fps: float = 0.0
        self.fps = 0.0
        self.running = True

        self.prev_tank_gray: np.ndarray | None = None
        self.prev_filter_gray: np.ndarray | None = None
        self.activity_ema = 0.0
        self.flow_ema = 0.0
        self.mask_cache_key: str = ""
        self.tank_mask: np.ndarray | None = None

        self.metrics = {
            "shrimp_count": 0,
            "activity_score": 0.0,
            "filter_flow_score": 0.0,
            "filter_status": "INIT",
            "fps": 0.0,
            "infer_ms": 0.0,
            "resolution": f"{FRAME_WIDTH}x{FRAME_HEIGHT}",
            "camera_source": initial_source,
            "camera_status": self.camera_status,
            "camera_error": "",
            "updated_at": time.time(),
        }

        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.tophat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))
        self.yolo_model = YOLO(str(MODEL_DIR), task="detect") if MODEL_DIR.exists() else None
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.detect_thread = threading.Thread(target=self._detect_loop, daemon=True)
        self.thread.start()
        self.detect_thread.start()

    def _open_source(self, source: str) -> tuple[cv2.VideoCapture | HttpMjpegCapture | None, str]:
        cap: cv2.VideoCapture | HttpMjpegCapture | None = None
        try:
            if source.isdigit():
                cap = cv2.VideoCapture(int(source), cv2.CAP_V4L2)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
                cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            elif source.lower().startswith(("http://", "https://")):
                cap = HttpMjpegCapture(source, timeout=5.0)
            else:
                cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if cap is not None and cap.isOpened():
                return cap, ""
        except Exception as exc:
            if cap is not None:
                cap.release()
            return None, f"카메라({source}) 연결 오류: {exc}"

        if cap is not None:
            cap.release()
        return None, f"카메라({source})에 연결할 수 없습니다."

    def request_source_switch(self, new_source: str) -> None:
        normalized = new_source.strip() or str(DEVICE_INDEX)
        with self.cap_lock:
            self.pending_source = normalized
            self.camera_status = "CONNECTING"
            self.camera_error = ""
            self.metrics["camera_source"] = normalized
            self.metrics["camera_status"] = self.camera_status
            self.metrics["camera_error"] = ""

    def _get_tank_mask(self, h: int, w: int) -> np.ndarray:
        poly = self.cfg["tank_polygon"]
        key = f"{w}x{h}:{poly}"
        if self.tank_mask is None or self.mask_cache_key != key:
            mask = np.zeros((h, w), dtype=np.uint8)
            if len(poly) >= 3:
                pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(mask, [pts], 255)
            else:
                mask[:, :] = 255
            self.tank_mask = mask
            self.mask_cache_key = key
        return self.tank_mask

    def _detect_loop(self) -> None:
        while self.running:
            with self.lock:
                frame = None if self.raw_frame is None else self.raw_frame.copy()
            if frame is None:
                time.sleep(0.1)
                continue

            h, w = frame.shape[:2]
            cfg = dict(self.cfg)
            mask_roi = self._get_tank_mask(h, w)
            use_yolo = (cfg.get("detector_mode", "yolo") == "yolo") and (self.yolo_model is not None)
            t0 = time.perf_counter()

            try:
                if use_yolo:
                    conf_th = float(cfg.get("yolo_conf", 0.35))
                    preds = self.yolo_model.predict(frame, imgsz=1024, conf=conf_th, verbose=False)
                    poly_np = (
                        np.array(cfg["tank_polygon"], dtype=np.int32)
                        if len(cfg["tank_polygon"]) >= 3
                        else None
                    )
                    shrimp_boxes: list[tuple[int, int, int, int, float]] = []
                    if preds and preds[0].boxes is not None:
                        for box in preds[0].boxes:
                            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                            conf = float(box.conf[0].item())
                            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                            if poly_np is not None and cv2.pointPolygonTest(poly_np, (cx, cy), False) < 0:
                                continue
                            shrimp_boxes.append((x1, y1, max(1, x2 - x1), max(1, y2 - y1), conf))
                    red_mask = None
                else:
                    # 1. 체리새우 탐지 (HSV + CIE LAB a-채널 Red-Green 대립축 결합 + ROI Mask)
                    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                    s_min = int(cfg["hsv_s_min"])
                    v_min = int(cfg["hsv_v_min"])
                    red1 = cv2.inRange(hsv, (0, s_min, v_min), (14, 255, 255))
                    red2 = cv2.inRange(hsv, (162, s_min, v_min), (180, 255, 255))
                    hsv_red = cv2.bitwise_or(red1, red2)

                    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                    _, a_ch, _ = cv2.split(lab)
                    lab_a_min = int(cfg.get("lab_a_min", 142))
                    _, lab_red = cv2.threshold(a_ch, lab_a_min, 255, cv2.THRESH_BINARY)

                    # 국소 배경 대비(Top-Hat): 주변 수초/돌보다 붉게 튀어나온 작은 개체(발색 빠진 새우) 추출
                    a_tophat = cv2.morphologyEx(a_ch, cv2.MORPH_TOPHAT, self.tophat_kernel)
                    top_hat_min = int(cfg.get("top_hat_min", 18))
                    _, tophat_red = cv2.threshold(a_tophat, top_hat_min, 255, cv2.THRESH_BINARY)
                    # 완전히 어두운 바닥 그림자(V < 35) 노이즈는 제외
                    _, v_valid = cv2.threshold(hsv[:, :, 2], 35, 255, cv2.THRESH_BINARY)
                    tophat_red = cv2.bitwise_and(tophat_red, v_valid)

                    # HSV + 전역 LAB + 국소 Top-Hat 통합
                    red_mask = cv2.bitwise_or(hsv_red, lab_red)
                    red_mask = cv2.bitwise_or(red_mask, tophat_red)
                    red_mask = cv2.bitwise_and(red_mask, mask_roi)
                    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, self.kernel, iterations=1)
                    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)

                    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    min_area = int(cfg["min_area"])
                    max_area = int(cfg["max_area"])

                    shrimp_boxes = []
                    for cnt in contours:
                        area = cv2.contourArea(cnt)
                        if min_area <= area <= max_area:
                            x, y, bw, bh = cv2.boundingRect(cnt)
                            shrimp_boxes.append((x, y, bw, bh, area))

                yolo_lines = []
                for (x, y, bw, bh, _) in shrimp_boxes:
                    cx = (x + bw / 2.0) / w
                    cy = (y + bh / 2.0) / h
                    nw = bw / w
                    nh = bh / h
                    yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                with self.lock:
                    self.latest_boxes = shrimp_boxes
                    self.latest_boxes_use_yolo = use_yolo
                    self.latest_red_mask = red_mask
                    self.latest_yolo_lines = yolo_lines
                    self.infer_ms = elapsed_ms
            except Exception as exc:
                print(f"[detect_loop] error: {exc}", flush=True)

            interval = max(0.2, float(self.cfg.get("infer_interval", 1.5)))
            slept = 0.0
            while self.running and slept < interval:
                step = min(0.1, interval - slept)
                time.sleep(step)
                slept += step

    def _render_frame(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        cfg = self.cfg
        mask_roi = self._get_tank_mask(h, w)

        with self.lock:
            shrimp_boxes = list(self.latest_boxes)
            use_yolo = self.latest_boxes_use_yolo
            red_mask = self.latest_red_mask
            infer_ms = self.infer_ms

        # 1. 어항 내부 활동량 계산 (프레임 차분 기반)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tank_gray = cv2.bitwise_and(gray, mask_roi)
        if self.prev_tank_gray is not None and self.prev_tank_gray.shape == tank_gray.shape:
            diff_tank = cv2.absdiff(tank_gray, self.prev_tank_gray)
            _, motion_mask = cv2.threshold(diff_tank, 18, 255, cv2.THRESH_BINARY)
            roi_pixels = max(1, int(cv2.countNonZero(mask_roi)))
            motion_ratio = (cv2.countNonZero(motion_mask) / roi_pixels) * 10000.0
            self.activity_ema = 0.85 * self.activity_ema + 0.15 * min(100.0, motion_ratio * 2.5)
        self.prev_tank_gray = tank_gray

        # 2. 여과기 출수구 유동량 계산
        fx1, fy1, fx2, fy2 = [int(v) for v in cfg["filter_box"]]
        fx1, fx2 = max(0, min(w - 1, min(fx1, fx2))), max(1, min(w, max(fx1, fx2)))
        fy1, fy2 = max(0, min(h - 1, min(fy1, fy2))), max(1, min(h, max(fy1, fy2)))
        filter_crop = gray[fy1:fy2, fx1:fx2]

        if self.prev_filter_gray is not None and self.prev_filter_gray.shape == filter_crop.shape:
            diff_filter = cv2.absdiff(filter_crop, self.prev_filter_gray)
            flow_raw = float(np.mean(diff_filter))
            self.flow_ema = 0.80 * self.flow_ema + 0.20 * flow_raw
        self.prev_filter_gray = filter_crop.copy()

        warn_th = float(cfg["flow_warn_threshold"])
        if self.flow_ema < max(1.0, warn_th * 0.35):
            filter_status = "STOPPED"
            filter_color = (0, 80, 255)
        elif self.flow_ema < warn_th:
            filter_status = "WEAK"
            filter_color = (0, 200, 255)
        else:
            filter_status = "NORMAL"
            filter_color = (50, 220, 120)

        # 3. 시각화 오버레이 (해상도 비례 스케일링)
        s = max(0.45, min(1.0, w / 2048.0))
        thick = max(1, int(round(3 * s)))
        font_thick = max(1, int(round(2 * s)))

        if cfg.get("show_mask", False) and red_mask is not None and red_mask.shape[:2] == (h, w):
            out = cv2.cvtColor(red_mask, cv2.COLOR_GRAY2BGR)
        else:
            out = frame.copy()

        poly = cfg["tank_polygon"]
        if len(poly) >= 3:
            pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(out, [pts], True, (45, 212, 191), thick)

        cv2.rectangle(out, (fx1, fy1), (fx2, fy2), filter_color, thick)
        filter_label_y = max(int(24 * s) + 4, fy1 - int(10 * s))
        cv2.putText(
            out,
            f"FILTER: {filter_status} ({self.flow_ema:.1f})",
            (fx1, filter_label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9 * s,
            filter_color,
            font_thick,
            cv2.LINE_AA,
        )

        for idx, (x, y, bw, bh, score) in enumerate(shrimp_boxes, start=1):
            bc = (45, 212, 191) if use_yolo else (0, 120, 255)
            cv2.rectangle(out, (x, y), (x + bw, y + bh), bc, thick)
            cv2.putText(
                out,
                f"#{idx} {score:.2f}" if use_yolo else f"#{idx}",
                (x, max(int(20 * s) + 2, y - int(6 * s))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7 * s,
                bc,
                font_thick,
                cv2.LINE_AA,
            )

        hud_pad = int(round(12 * s))
        hud_w = min(w - hud_pad * 2, int(round(740 * s)))
        hud_h = int(round(108 * s))
        cv2.rectangle(out, (hud_pad, hud_pad), (hud_pad + hud_w, hud_pad + hud_h), (13, 17, 23), -1)
        cv2.putText(
            out,
            f"SHRIMP: {len(shrimp_boxes)} | ACT: {self.activity_ema:.1f} | {self.fps:.1f} FPS",
            (hud_pad + int(round(14 * s)), hud_pad + int(round(42 * s))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85 * s,
            (45, 212, 191),
            font_thick,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            f"FILTER: {self.flow_ema:.1f} [{filter_status}] | AI: {infer_ms:.0f}ms",
            (hud_pad + int(round(14 * s)), hud_pad + int(round(84 * s))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8 * s,
            filter_color,
            font_thick,
            cv2.LINE_AA,
        )

        self.metrics = {
            "shrimp_count": len(shrimp_boxes),
            "activity_score": round(self.activity_ema, 2),
            "filter_flow_score": round(self.flow_ema, 2),
            "filter_status": filter_status,
            "fps": round(self.fps, 1),
            "infer_ms": round(infer_ms, 1),
            "resolution": f"{w}x{h}",
            "camera_source": self.active_source,
            "camera_status": self.camera_status,
            "camera_error": self.camera_error,
            "updated_at": time.time(),
        }
        return out

    def _capture_loop(self) -> None:
        prev_t = time.time()
        last_render_t = 0.0
        render_interval = 1.0 / 24.0
        count = 0
        fail_count = 0
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 75]

        while self.running:
            target: str | None = None
            with self.cap_lock:
                if self.pending_source is not None:
                    target = self.pending_source
                    self.pending_source = None

            if target is not None:
                if self.cap is not None:
                    self.cap.release()
                    self.cap = None
                self.active_source = target
                self.camera_status = "CONNECTING"
                self.camera_error = ""
                cap, err = self._open_source(target)
                self.cap = cap
                self.prev_tank_gray = None
                self.prev_filter_gray = None
                self.mask_cache_key = ""
                with self.lock:
                    self.raw_frame = None
                    self.latest_boxes = []
                    self.latest_red_mask = None
                    self.latest_yolo_lines = []
                fail_count = 0
                prev_t = time.time()
                last_render_t = 0.0
                count = 0
                if cap is not None:
                    self.camera_status = "CONNECTED"
                    self.camera_error = ""
                else:
                    self.camera_status = "ERROR"
                    self.camera_error = err
                self.metrics.update({
                    "camera_source": self.active_source,
                    "camera_status": self.camera_status,
                    "camera_error": self.camera_error,
                    "updated_at": time.time(),
                })
                if cap is None:
                    time.sleep(1.5)
                    continue

            if self.cap is None:
                self.camera_status = "RECONNECTING"
                self.metrics.update({
                    "camera_source": self.active_source,
                    "camera_status": self.camera_status,
                    "camera_error": self.camera_error,
                    "updated_at": time.time(),
                })
                time.sleep(1.5)
                if self.active_source:
                    with self.cap_lock:
                        if self.pending_source is None:
                            self.pending_source = self.active_source
                continue

            ok, img = self.cap.read()
            if not ok:
                fail_count += 1
                self.camera_status = "RECONNECTING"
                self.metrics.update({
                    "camera_source": self.active_source,
                    "camera_status": self.camera_status,
                    "camera_error": self.camera_error or f"프레임 수신 실패 ({fail_count}/3)",
                    "updated_at": time.time(),
                })
                if fail_count >= 3:
                    fail_count = 0
                    with self.cap_lock:
                        if self.pending_source is None and self.active_source:
                            self.pending_source = self.active_source
                time.sleep(0.3)
                continue

            fail_count = 0
            self.camera_status = "CONNECTED"
            self.camera_error = ""

            with self.lock:
                self.raw_frame = img

            now = time.time()
            if now - last_render_t < render_interval:
                continue
            last_render_t = now

            count += 1
            if now - prev_t >= 1.0:
                self.fps = count / (now - prev_t)
                self.stream_fps = self.fps
                count = 0
                prev_t = now

            annotated = self._render_frame(img)
            ah, aw = annotated.shape[:2]
            stream_h = max(1, int(ah * STREAM_WIDTH / max(1, aw)))
            stream_img = cv2.resize(
                annotated, (STREAM_WIDTH, stream_h), interpolation=cv2.INTER_AREA
            )
            ok_enc, buf = cv2.imencode(".jpg", stream_img, encode_params)
            if ok_enc:
                jpg_bytes = buf.tobytes()
                with self.jpeg_cond:
                    self.latest_jpeg = jpg_bytes
                    self.jpeg_seq += 1
                    self.jpeg_cond.notify_all()

    def get_jpeg(self) -> bytes | None:
        with self.jpeg_cond:
            return self.latest_jpeg

    def wait_next_jpeg(self, last_seq: int, timeout: float = 1.0) -> tuple[int, bytes | None]:
        with self.jpeg_cond:
            if self.jpeg_seq == last_seq:
                self.jpeg_cond.wait(timeout=timeout)
            return self.jpeg_seq, self.latest_jpeg

    def capture_sample(self) -> dict:
        with self.lock:
            if self.raw_frame is None:
                return {"ok": False, "error": "no frame"}
            img = self.raw_frame.copy()
            lines = list(self.latest_yolo_lines)

        ts = time.strftime("%Y%m%d_%H%M%S")
        ms = int((time.time() % 1) * 1000)
        stem = f"shrimp_{ts}_{ms:03d}"
        img_path = DATASET_IMG_DIR / f"{stem}.jpg"
        lbl_path = DATASET_LBL_DIR / f"{stem}.txt"

        cv2.imwrite(str(img_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        total = len(list(DATASET_IMG_DIR.glob("*.jpg")))
        return {"ok": True, "file": stem, "boxes": len(lines), "total": total}

    def release(self) -> None:
        self.running = False
        with self.jpeg_cond:
            self.jpeg_cond.notify_all()
        self.thread.join(timeout=1.5)
        self.detect_thread.join(timeout=1.5)
        if self.cap is not None:
            self.cap.release()
            self.cap = None


app = FastAPI(title="Fish Tank Vision Monitor")
monitor: VisionMonitor | None = None


@app.on_event("startup")
def startup_event() -> None:
    global monitor
    monitor = VisionMonitor(DEVICE_INDEX)


@app.on_event("shutdown")
def shutdown_event() -> None:
    if monitor is not None:
        monitor.release()


@app.get("/api/status")
def get_status() -> JSONResponse:
    if monitor is None:
        return JSONResponse({"error": "initializing"}, status_code=503)
    total = len(list(DATASET_IMG_DIR.glob("*.jpg")))
    return JSONResponse({
        **monitor.metrics,
        "camera_source": monitor.active_source or str(monitor.cfg.get("camera_source", DEVICE_INDEX)),
        "camera_status": monitor.camera_status,
        "camera_error": monitor.camera_error,
        "dataset_count": total,
        "config": monitor.cfg,
    })


@app.post("/api/capture")
def capture_dataset() -> JSONResponse:
    if monitor is None:
        return JSONResponse({"error": "initializing"}, status_code=503)
    return JSONResponse(monitor.capture_sample())


@app.post("/api/config")
def update_config(payload: ConfigUpdate) -> JSONResponse:
    if monitor is None:
        return JSONResponse({"error": "initializing"}, status_code=503)
    updates = {k: v for k, v in payload.model_dump().items() if v is not None}
    switch_src: str | None = None
    if "camera_source" in updates:
        switch_src = str(updates["camera_source"]).strip() or str(DEVICE_INDEX)
        updates["camera_source"] = switch_src
    monitor.cfg.update(updates)
    monitor.mask_cache_key = ""
    save_config(monitor.cfg)
    if switch_src is not None:
        monitor.request_source_switch(switch_src)
    return JSONResponse({"ok": True, "config": monitor.cfg})


@app.get("/video")
def video_feed() -> StreamingResponse:
    def generator():
        last_seq = -1
        while True:
            if monitor is None:
                time.sleep(0.1)
                continue
            seq, jpg = monitor.wait_next_jpeg(last_seq, timeout=1.0)
            if jpg is None or seq == last_seq:
                continue
            last_seq = seq
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )

    return StreamingResponse(
        generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Fish Tank Vision Monitor</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: #0d1117; color: #e6edf3; font-family: system-ui, sans-serif; padding: 16px; }}
    .wrap {{ max-width: 1200px; margin: 0 auto; display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 16px; }}
    @media (max-width: 960px) {{ .wrap {{ grid-template-columns: 1fr; }} }}
    .viewer {{ border: 1px solid #30363d; border-radius: 12px; overflow: hidden; background: #000; position: relative; }}
    .viewer img {{ display: block; width: 100%; height: auto; cursor: crosshair; }}
    .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 16px; display: flex; flex-direction: column; gap: 14px; font-size: 13px; }}
    h1 {{ font-size: 1rem; margin: 0 0 12px; color: #2dd4bf; font-family: monospace; }}
    .stat-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
    .stat {{ background: #0d1117; border: 1px solid #30363d; border-radius: 8px; padding: 10px; }}
    .stat .label {{ font-size: 11px; color: #8b949e; }}
    .stat .val {{ font-size: 18px; font-weight: 700; color: #2dd4bf; margin-top: 2px; font-family: monospace; }}
    button {{ background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 8px; padding: 8px 10px; cursor: pointer; font-size: 12px; }}
    button.active {{ background: #0f766e; border-color: #2dd4bf; color: #fff; }}
    button.primary {{ background: #2dd4bf; color: #0d1117; font-weight: 600; border: 0; }}
    label {{ display: flex; flex-direction: column; gap: 4px; color: #8b949e; font-size: 12px; }}
    .hint {{ font-size: 11px; color: #8b949e; line-height: 1.45; background: #0d1117; padding: 8px 10px; border-radius: 8px; border: 1px solid #30363d; }}
  </style>
</head>
<body>
  <div style="max-width:1200px;margin:0 auto;">
    <h1>ODROID-H3 // Fish Tank Vision AI (Shrimp &amp; Filter Monitor)</h1>
  </div>
  <div class="wrap">
    <div class="viewer">
      <img id="stream" src="/video" alt="Fish Tank Stream" draggable="false" />
      <svg id="roi-overlay" viewBox="0 0 2048 1536" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;"></svg>
    </div>
    <div class="panel">
      <div class="stat-grid">
        <div class="stat"><div class="label">탐지 새우</div><div class="val" id="m-shrimp">-</div></div>
        <div class="stat"><div class="label">활동량</div><div class="val" id="m-act">-</div></div>
        <div class="stat"><div class="label">출수 유동</div><div class="val" id="m-flow">-</div></div>
        <div class="stat"><div class="label">여과기</div><div class="val" id="m-fstat">-</div></div>
      </div>

      <div style="display:flex;flex-direction:column;gap:6px;border-top:1px solid #30363d;padding-top:10px;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong style="font-size:12px;">카메라 소스 (USB / 스마트폰 RTSP·HTTP)</strong>
          <button id="btn-usb-cam" onclick="useUsbCam()" style="padding:4px 8px;font-size:11px;">USB 웹캠 (0)</button>
        </div>
        <div style="display:flex;gap:6px;">
          <input type="text" id="cam-source" placeholder="rtsp://192.168.219.x:8080/h264.sdp 또는 http://.../video" style="flex:1;min-width:0;background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:8px;padding:6px 8px;font-size:11px;" />
          <button class="primary" onclick="applyCamSource()">연결</button>
        </div>
        <div class="hint" id="cam-status">연결 상태 확인 중...</div>
      </div>

      <div style="display:flex;flex-direction:column;gap:6px;">
        <strong style="font-size:12px;">ROI 영역 클릭 지정</strong>
        <div style="display:flex;gap:6px;">
          <button id="btn-tank" onclick="setMode('tank')">어항 ROI 찍기</button>
          <button id="btn-filter" onclick="setMode('filter')">여과기 2점 찍기</button>
        </div>
        <div class="hint" id="hint">버튼을 누른 뒤 왼쪽 화면을 클릭해 영역을 지정하세요.</div>
        <div style="display:flex;gap:6px;">
          <button class="primary" style="flex:1;" onclick="saveRoi()">ROI 저장</button>
          <button onclick="resetClicks()">취소</button>
        </div>
      </div>

      <div style="display:flex;flex-direction:column;gap:8px;border-top:1px solid #30363d;padding-top:10px;">
        <strong style="font-size:12px;">탐지 엔진 (YOLO AI vs 색상)</strong>
        <div style="display:flex;gap:6px;">
          <button id="btn-mode-yolo" onclick="setDetector('yolo')" style="flex:1;">YOLO AI</button>
          <button id="btn-mode-color" onclick="setDetector('color')" style="flex:1;">색상 필터</button>
        </div>
        <label>YOLO 신뢰도: <span id="v-conf">0.35</span>
          <input type="range" id="yolo_conf" min="0.15" max="0.85" step="0.05" value="0.35" oninput="syncSliders()" onchange="pushTuning()" />
        </label>
        <label>AI 추론 주기 (초): <span id="v-interval">1.5</span>s
          <input type="range" id="infer_interval" min="0.3" max="5.0" step="0.1" value="1.5" oninput="syncSliders()" onchange="pushTuning()" />
        </label>
        <strong style="font-size:12px;">색상 필터 튜닝</strong>
        <label>채도 최소 (S min): <span id="v-s">80</span>
          <input type="range" id="s_min" min="30" max="180" value="80" oninput="syncSliders()" onchange="pushTuning()" />
        </label>
        <label>명도 최소 (V min): <span id="v-v">50</span>
          <input type="range" id="v_min" min="20" max="180" value="50" oninput="syncSliders()" onchange="pushTuning()" />
        </label>
        <label>LAB 빨강-초록 민감도 (a min): <span id="v-lab">142</span>
          <input type="range" id="lab_a_min" min="128" max="175" value="142" oninput="syncSliders()" onchange="pushTuning()" />
        </label>
        <label>국소 대비 (Top-Hat min): <span id="v-th">18</span>
          <input type="range" id="top_hat_min" min="8" max="45" value="18" oninput="syncSliders()" onchange="pushTuning()" />
        </label>
        <label>최소 면적 (px): <span id="v-a">20</span>
          <input type="range" id="min_area" min="5" max="150" value="20" oninput="syncSliders()" onchange="pushTuning()" />
        </label>
        <button id="btn-mask" onclick="toggleMask()">마스크 디버그 보기: OFF</button>
      </div>

      <div style="display:flex;flex-direction:column;gap:6px;border-top:1px solid #30363d;padding-top:10px;">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong style="font-size:12px;">YOLO 데이터셋 수집</strong>
          <span style="font-size:11px;color:#2dd4bf;font-family:monospace;">누적: <span id="ds-count">0</span>장</span>
        </div>
        <button class="primary" onclick="captureSample()">현재 프레임 + 라벨 저장 (단축키 S)</button>
        <div class="hint" id="ds-hint">잘 잡힌 순간에 버튼이나 키보드 S를 누르세요.</div>
      </div>
    </div>
  </div>

  <script>
    let W = {FRAME_WIDTH}, H = {FRAME_HEIGHT};
    let mode = null;
    let pts = [];
    let tunedInit = false;

    function drawOverlay() {{
      const svg = document.getElementById('roi-overlay');
      if (!pts.length) {{ svg.innerHTML = ''; return; }}
      let html = '';
      if (mode === 'tank' && pts.length >= 2) {{
        const pStr = pts.map(p => p.join(',')).join(' ');
        html += `<polyline points="${{pStr}}" fill="rgba(250,204,21,0.15)" stroke="#facc15" stroke-width="6" />`;
      }}
      pts.forEach((p, i) => {{
        html += `<circle cx="${{p[0]}}" cy="${{p[1]}}" r="14" fill="#facc15" stroke="#0d1117" stroke-width="4" />`;
        html += `<text x="${{p[0] + 18}}" y="${{p[1] + 8}}" fill="#facc15" font-size="34" font-weight="bold">${{i + 1}}</text>`;
      }});
      svg.innerHTML = html;
    }}

    function setMode(m) {{
      mode = m;
      pts = [];
      drawOverlay();
      document.getElementById('btn-tank').classList.toggle('active', m === 'tank');
      document.getElementById('btn-filter').classList.toggle('active', m === 'filter');
      document.getElementById('hint').textContent = m === 'tank'
        ? '어항 내부 꼭짓점(유리벽 반사 제외)을 4~6개 클릭한 뒤 [ROI 저장]을 누르세요.'
        : '여과기 출수구 좌상단, 우하단 2점을 클릭하면 자동 저장됩니다.';
    }}

    function resetClicks() {{
      mode = null; pts = [];
      drawOverlay();
      document.getElementById('btn-tank').classList.remove('active');
      document.getElementById('btn-filter').classList.remove('active');
    }}

    document.getElementById('stream').addEventListener('pointerdown', async (e) => {{
      if (!mode) return;
      e.preventDefault();
      const rect = e.target.getBoundingClientRect();
      const x = Math.round((e.clientX - rect.left) * W / rect.width);
      const y = Math.round((e.clientY - rect.top) * H / rect.height);
      pts.push([x, y]);
      drawOverlay();

      if (mode === 'filter' && pts.length === 2) {{
        const res = await fetch('/api/config', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ filter_box: [pts[0][0], pts[0][1], pts[1][0], pts[1][1]] }})
        }});
        document.getElementById('hint').textContent = res.ok ? '여과기 ROI 저장 완료!' : '저장 실패: ' + res.status;
        resetClicks();
      }} else {{
        document.getElementById('hint').textContent = `선택된 점: ${{pts.length}}개 (계속 찍거나 [ROI 저장] 클릭)`;
      }}
    }});

    async function saveRoi() {{
      if (mode === 'tank' && pts.length >= 3) {{
        const res = await fetch('/api/config', {{
          method: 'POST',
          headers: {{ 'Content-Type': 'application/json' }},
          body: JSON.stringify({{ tank_polygon: pts }})
        }});
        document.getElementById('hint').textContent = res.ok ? `어항 ROI 저장 완료! (${{pts.length}}개 점)` : '저장 실패: ' + res.status;
        resetClicks();
      }} else {{
        document.getElementById('hint').textContent = '먼저 [어항 ROI 찍기]를 누르고 최소 3개 이상 점을 찍어주세요.';
      }}
    }}

    let showMask = false;
    let detectorMode = 'yolo';
    function syncSliders() {{
      document.getElementById('v-s').textContent = document.getElementById('s_min').value;
      document.getElementById('v-v').textContent = document.getElementById('v_min').value;
      document.getElementById('v-lab').textContent = document.getElementById('lab_a_min').value;
      document.getElementById('v-th').textContent = document.getElementById('top_hat_min').value;
      document.getElementById('v-a').textContent = document.getElementById('min_area').value;
      document.getElementById('v-conf').textContent = document.getElementById('yolo_conf').value;
      document.getElementById('v-interval').textContent = document.getElementById('infer_interval').value;
    }}

    async function pushTuning() {{
      await fetch('/api/config', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{
          hsv_s_min: Number(document.getElementById('s_min').value),
          hsv_v_min: Number(document.getElementById('v_min').value),
          lab_a_min: Number(document.getElementById('lab_a_min').value),
          top_hat_min: Number(document.getElementById('top_hat_min').value),
          min_area: Number(document.getElementById('min_area').value),
          show_mask: showMask,
          detector_mode: detectorMode,
          yolo_conf: Number(document.getElementById('yolo_conf').value),
          infer_interval: Number(document.getElementById('infer_interval').value),
        }})
      }});
    }}

    function setDetector(m) {{ detectorMode = m; document.getElementById('btn-mode-yolo').classList.toggle('active', m==='yolo'); document.getElementById('btn-mode-color').classList.toggle('active', m==='color'); pushTuning(); }}
    function toggleMask() {{
      showMask = !showMask;
      const btn = document.getElementById('btn-mask');
      btn.classList.toggle('active', showMask);
      btn.textContent = '마스크 디버그 보기: ' + (showMask ? 'ON' : 'OFF');
      pushTuning();
    }}

    async function applyCamSource() {{
      const src = document.getElementById('cam-source').value.trim() || '0';
      document.getElementById('cam-status').textContent = `연결 요청 중: ${{src}}`;
      await fetch('/api/config', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ camera_source: src }})
      }});
    }}

    async function useUsbCam() {{
      document.getElementById('cam-source').value = '0';
      await applyCamSource();
    }}

    async function poll() {{
      try {{
        const res = await fetch('/api/status');
        const d = await res.json();
        document.getElementById('m-shrimp').textContent = d.shrimp_count + ' 마리';
        document.getElementById('m-act').textContent = d.activity_score;
        document.getElementById('m-flow').textContent = d.filter_flow_score;
        document.getElementById('m-fstat').textContent = d.filter_status;
        if (d.resolution && d.resolution.includes('x')) {{
          const [rw, rh] = d.resolution.split('x').map(Number);
          if (rw > 0 && rh > 0 && (rw !== W || rh !== H)) {{
            W = rw; H = rh;
            document.getElementById('roi-overlay').setAttribute('viewBox', `0 0 ${{W}} ${{H}}`);
          }}
        }}
        const statusParts = [d.camera_status || 'UNKNOWN', d.resolution || '-'];
        if (d.camera_error) statusParts.push(d.camera_error);
        document.getElementById('cam-status').textContent = statusParts.join(' · ');
        document.getElementById('btn-usb-cam').classList.toggle('active', String(d.camera_source ?? '') === '0');
        if (d.dataset_count !== undefined) document.getElementById('ds-count').textContent = d.dataset_count;
        if (!tunedInit && d.config) {{
          document.getElementById('cam-source').value = d.config.camera_source ?? '0';
          document.getElementById('s_min').value = d.config.hsv_s_min;
          document.getElementById('v_min').value = d.config.hsv_v_min;
          document.getElementById('lab_a_min').value = d.config.lab_a_min ?? 142;
          document.getElementById('top_hat_min').value = d.config.top_hat_min ?? 18;
          document.getElementById('min_area').value = d.config.min_area;
          showMask = Boolean(d.config.show_mask); detectorMode = d.config.detector_mode || 'yolo'; document.getElementById('yolo_conf').value = d.config.yolo_conf ?? 0.35; document.getElementById('infer_interval').value = d.config.infer_interval ?? 1.5; document.getElementById('btn-mode-yolo').classList.toggle('active', detectorMode==='yolo'); document.getElementById('btn-mode-color').classList.toggle('active', detectorMode==='color');
          const mBtn = document.getElementById('btn-mask');
          mBtn.classList.toggle('active', showMask);
          mBtn.textContent = '마스크 디버그 보기: ' + (showMask ? 'ON' : 'OFF');
          syncSliders();
          tunedInit = true;
        }}
      }} catch {{}}
    }}
    async function captureSample() {{
      const res = await fetch('/api/capture', {{ method: 'POST' }});
      const d = await res.json();
      if (d.ok) {{
        document.getElementById('ds-count').textContent = d.total;
        document.getElementById('ds-hint').textContent = `저장 완료: ${{d.file}} (박스 ${{d.boxes}}개)`;
      }}
    }}

    window.addEventListener('keydown', (e) => {{
      if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
      if (e.key.toLowerCase() === 's' && !e.repeat) {{
        e.preventDefault();
        captureSample();
      }}
    }});

    setInterval(poll, 1000);
    poll();
  </script>
</body>
</html>"""
