"""Lưu trữ: MySQL giữ nhân viên và lịch sử, Qdrant giữ vector khuôn mặt."""
from contextlib import contextmanager
from datetime import date, datetime
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import pymysql
from qdrant_client import QdrantClient, models

from app import config
from app.face import EMBEDDING_DIM

DUPLICATE_KEY = 1062  # mã lỗi của MySQL khi trùng khóa chính

qdrant = QdrantClient(
    host=config.QDRANT_HOST,
    port=config.QDRANT_HTTP_PORT,
    timeout=5,
    check_compatibility=False,  # không gọi Qdrant ngay lúc khởi động
)


class AlreadyRecorded(Exception):
    """Hôm nay đã điểm danh loại này rồi."""


class AlreadyEnrolled(Exception):
    """Mã nhân viên đã có người dùng."""


@contextmanager
def mysql():
    """Mở kết nối; thành công thì commit, có lỗi thì hủy mọi thay đổi."""
    connection = pymysql.connect(
        host=config.MYSQL_HOST,
        port=config.MYSQL_PORT,
        user=config.MYSQL_USER,
        password=config.MYSQL_PASSWORD,
        database=config.MYSQL_DATABASE,
        charset="utf8mb4",
        connect_timeout=5,
        cursorclass=pymysql.cursors.DictCursor,
    )
    try:
        with connection.cursor() as cursor:
            yield cursor
        connection.commit()
    finally:
        connection.close()


def _ensure_collection() -> None:
    if qdrant.collection_exists(config.QDRANT_COLLECTION):
        return
    try:
        qdrant.create_collection(
            config.QDRANT_COLLECTION,
            vectors_config=models.VectorParams(
                size=EMBEDDING_DIM, distance=models.Distance.COSINE
            ),
        )
    except Exception:
        # Pod khác có thể vừa tạo xong. Nếu vẫn chưa có thì mới là lỗi thật.
        if not qdrant.collection_exists(config.QDRANT_COLLECTION):
            raise


def save_employee(
    employee_id: str, full_name: str, embedding: np.ndarray, replace: bool
) -> None:
    _ensure_collection()
    sql = "INSERT INTO staffs (employee_id, full_name) VALUES (%s, %s)"
    if replace:
        sql += " ON DUPLICATE KEY UPDATE full_name = VALUES(full_name)"
    with mysql() as cursor:
        try:
            cursor.execute(sql, (employee_id, full_name))
        except pymysql.err.IntegrityError as exc:
            if exc.args[0] == DUPLICATE_KEY:
                raise AlreadyEnrolled from exc
            raise
        # Nằm trong khối MySQL: Qdrant lỗi thì nhân viên cũng không được lưu.
        # Cùng employee_id cho ra cùng id, nên đăng ký lại sẽ thay ảnh cũ.
        qdrant.upsert(
            config.QDRANT_COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, employee_id)),
                    vector=embedding.tolist(),
                    payload={"employee_id": employee_id},
                )
            ],
            wait=True,
        )


def find_employee(embedding: np.ndarray) -> tuple[str | None, float]:
    """Trả về (mã nhân viên giống nhất, điểm). Người lạ thì mã là None."""
    if not qdrant.collection_exists(config.QDRANT_COLLECTION):
        return None, 0.0
    points = qdrant.query_points(
        config.QDRANT_COLLECTION, query=embedding.tolist(), limit=1
    ).points
    if not points:
        return None, 0.0
    best = points[0]
    if best.score < config.SIMILARITY_THRESHOLD:
        return None, best.score
    return best.payload["employee_id"], best.score


def get_active_name(employee_id: str) -> str | None:
    with mysql() as cursor:
        cursor.execute(
            "SELECT full_name FROM staffs WHERE employee_id = %s AND status = 'active'",
            (employee_id,),
        )
        row = cursor.fetchone()
    return row["full_name"] if row else None


def record_attendance(employee_id: str, kind: str, now: datetime, on_time: bool) -> None:
    try:
        with mysql() as cursor:
            cursor.execute(
                "INSERT INTO attendances (employee_id, type, check_time, check_date, on_time) "
                "VALUES (%s, %s, %s, %s, %s)",
                (employee_id, kind, now.replace(tzinfo=None), now.date(), on_time),
            )
    except pymysql.err.IntegrityError as exc:
        if exc.args[0] == DUPLICATE_KEY:
            raise AlreadyRecorded from exc
        raise


def list_attendance(day: date) -> list[dict]:
    with mysql() as cursor:
        cursor.execute(
            "SELECT a.employee_id, s.full_name, a.type, a.check_time, a.on_time "
            "FROM attendances a JOIN staffs s USING (employee_id) "
            "WHERE a.check_date = %s ORDER BY a.check_time",
            (day,),
        )
        rows = cursor.fetchall()
    return [{**row, "on_time": bool(row["on_time"])} for row in rows]
