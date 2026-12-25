# Build nhiều tầng: tầng 1 và 2 để chuẩn bị, chỉ tầng 3 thành image cuối.

# --- Tầng 1: cài thư viện Python ---
# insightface phải biên dịch khi cài. Bản đầy đủ (không slim) có sẵn g++ cho việc này.
FROM python:3.11 AS deps
COPY requirements.txt .
# --prefix gom mọi thứ vào /install để lát nữa chép sang cho gọn
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# --- Tầng 2: tải model, kiểm tra mã sha256 để chắc file không bị đổi ---
FROM python:3.11-slim AS model
ADD --checksum=sha256:5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91 \
    https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/det_10g.onnx \
    /models/buffalo_l/det_10g.onnx
ADD --checksum=sha256:4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43 \
    https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx \
    /models/buffalo_l/w600k_r50.onnx
# File tải bằng ADD chỉ root đọc được, mở quyền đọc cho user thường
RUN chmod -R a+rX /models

# --- Tầng 3: image cuối ---
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp NO_ALBUMENTATIONS_UPDATE=1
WORKDIR /app
# Thứ tự từ ít đổi đến hay đổi: sửa code thì chỉ dòng COPY app phải làm lại
COPY --from=deps /install /usr/local
COPY --from=model /models /opt/insightface/models
COPY app ./app
# Không chạy bằng root
RUN useradd --uid 1000 app
USER 1000
# Để gần cuối: phiên bản đổi mỗi lần build, các tầng ở trên vẫn dùng lại cache
ARG APP_VERSION=dev
ENV APP_VERSION=$APP_VERSION
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
