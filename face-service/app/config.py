"""Đọc cấu hình từ biến môi trường. Trên K8s, chúng đến từ ConfigMap và Secret."""
import os
from datetime import time
from zoneinfo import ZoneInfo

MYSQL_HOST = os.getenv("MYSQL_HOST", "mysql")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "attendance")
MYSQL_USER = os.getenv("MYSQL_USER", "app")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")

QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
# Không đặt tên là QDRANT_PORT: K8s tự tạo biến <TÊN SERVICE>_PORT cho Service
# có clusterIP, giá trị dạng "tcp://10.96.0.1:6333", sẽ đè lên và gây lỗi.
QDRANT_HTTP_PORT = int(os.getenv("QDRANT_HTTP_PORT", "6333"))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "face_embeddings")

MODEL_ROOT = os.getenv("MODEL_ROOT", "/opt/insightface")

# Điểm giống nhau từ 0 đến 1. Thấp hơn ngưỡng này thì coi là người lạ.
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.55"))

TIMEZONE = ZoneInfo(os.getenv("APP_TIMEZONE", "Asia/Ho_Chi_Minh"))
CHECKIN_DEADLINE = time.fromisoformat(os.getenv("CHECKIN_DEADLINE", "08:00"))
CHECKOUT_START = time.fromisoformat(os.getenv("CHECKOUT_START", "16:30"))
