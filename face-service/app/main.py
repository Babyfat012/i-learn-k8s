"""API và trang web: đăng ký khuôn mặt, điểm danh bằng ảnh, xem danh sách."""
import logging
import os
import re
import socket
import threading
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app import config, store
from app.face import FaceError, FaceModel

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("face-service")

VERSION = os.getenv("APP_VERSION", "dev")  # CI truyền vào lúc build
INDEX_HTML = Path(__file__).parent / "static" / "index.html"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
model = FaceModel()


def load_model() -> None:
    try:
        log.info("Đang nạp model...")
        model.load()
        log.info("Model đã sẵn sàng")
    except Exception:
        # Tắt hẳn để K8s thấy pod lỗi và khởi động lại, thay vì sống mà vô dụng.
        log.exception("Không nạp được model")
        os._exit(1)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Nạp model ở luồng riêng: /health trả lời ngay, còn /ready phải đợi.
    threading.Thread(target=load_model, daemon=True).start()
    yield


app = FastAPI(title="face-service", lifespan=lifespan)


# Các hàm dùng "def" thay vì "async def": FastAPI chạy chúng ở luồng riêng,
# nên lúc đang nhận diện, /health vẫn trả lời nhanh.


@app.get("/health")
def health() -> dict:
    """Tiến trình còn sống không? Dùng cho liveness probe."""
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    """Đã nhận request được chưa? Dùng cho readiness probe."""
    if not model.ready:
        raise HTTPException(503, "Model chưa nạp xong")
    return {"status": "ready"}


@app.get("/info")
def info() -> dict:
    """Phiên bản và pod đang trả lời, hiện ở góc trang web."""
    return {"version": VERSION, "pod": socket.gethostname(), "ready": model.ready}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    # no-cache: có bản mới thì trình duyệt lấy ngay, không dùng trang cũ
    return FileResponse(INDEX_HTML, headers={"Cache-Control": "no-cache"})


def embed_upload(image: UploadFile):
    if not model.ready:
        raise HTTPException(503, "Model chưa nạp xong")
    data = image.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Ảnh lớn hơn 10MB")
    try:
        return model.embed(data)
    except FaceError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/employees", status_code=201)
def enroll(
    employee_id: Annotated[str, Form(min_length=1, max_length=20)],
    full_name: Annotated[str, Form(min_length=1, max_length=100)],
    image: UploadFile,
    replace: Annotated[bool, Form()] = False,
) -> dict:
    """Đăng ký khuôn mặt. Mã đã có thì báo lỗi, trừ khi gửi replace=true."""
    # MySQL coi "nv001" và "NV001" là một, còn Qdrant coi là hai.
    # Luôn đổi sang chữ hoa để hai nơi khớp nhau.
    employee_id = employee_id.strip().upper()
    if not re.fullmatch(r"[A-Z0-9_-]+", employee_id):
        raise HTTPException(422, "Mã nhân viên chỉ gồm chữ không dấu, số, dấu - và _")
    try:
        store.save_employee(employee_id, full_name, embed_upload(image), replace)
    except store.AlreadyEnrolled as exc:
        raise HTTPException(409, f"Mã {employee_id} đã có người đăng ký") from exc
    return {"employee_id": employee_id, "full_name": full_name}


@app.post("/attendance", status_code=201)
def attend(
    type: Annotated[Literal["checkin", "checkout"], Form()],
    image: UploadFile,
) -> dict:
    """Nhận ra người trong ảnh rồi ghi giờ điểm danh."""
    employee_id, score = store.find_employee(embed_upload(image))
    full_name = store.get_active_name(employee_id) if employee_id else None
    if full_name is None:
        raise HTTPException(404, f"Không nhận ra người này (điểm cao nhất {score:.2f})")

    now = datetime.now(config.TIMEZONE)
    if type == "checkin":
        on_time = now.time() <= config.CHECKIN_DEADLINE
    else:
        on_time = now.time() >= config.CHECKOUT_START
    try:
        store.record_attendance(employee_id, type, now, on_time)
    except store.AlreadyRecorded as exc:
        raise HTTPException(409, f"{full_name} đã {type} hôm nay rồi") from exc

    return {
        "employee_id": employee_id,
        "full_name": full_name,
        "type": type,
        "time": now.isoformat(timespec="seconds"),
        "on_time": on_time,
        "score": round(score, 3),
        "pod": socket.gethostname(),  # để thấy pod nào xử lý khi có nhiều pod
    }


@app.get("/attendance")
def attendance(day: date | None = None) -> list[dict]:
    """Danh sách điểm danh của một ngày, mặc định là hôm nay."""
    return store.list_attendance(day or datetime.now(config.TIMEZONE).date())
