"""Phần Machine Learning: ảnh vào, vector 512 số ra."""
import threading

import cv2
import numpy as np

from app import config

EMBEDDING_DIM = 512
MIN_FACE_SCORE = 0.5


class FaceError(Exception):
    """Ảnh không dùng được, ví dụ không có mặt hoặc có nhiều mặt."""


class FaceModel:
    def __init__(self) -> None:
        self._app = None
        # Mỗi lúc chỉ nhận diện 1 ảnh, để CPU và RAM không tăng vọt.
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._app is not None

    def load(self) -> None:
        # Import ở đây vì thư viện nặng, để server mở cổng được ngay.
        from insightface.app import FaceAnalysis

        face_app = FaceAnalysis(
            name="buffalo_l",
            root=config.MODEL_ROOT,
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        face_app.prepare(ctx_id=-1, det_thresh=MIN_FACE_SCORE, det_size=(640, 640))
        self._app = face_app

    def embed(self, image_bytes: bytes) -> np.ndarray:
        image = None
        if image_bytes:
            image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise FaceError("File gửi lên không phải ảnh hợp lệ")

        with self._lock:
            faces = self._app.get(image)

        if not faces:
            raise FaceError("Không thấy khuôn mặt nào trong ảnh")
        if len(faces) > 1:
            raise FaceError(f"Ảnh có {len(faces)} khuôn mặt, chỉ được có 1")
        return faces[0].normed_embedding
