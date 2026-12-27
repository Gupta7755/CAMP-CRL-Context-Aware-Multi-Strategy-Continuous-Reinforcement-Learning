# Backend: FastAPI + SUMO + YOLOX (CPU). Build from the project root:  docker build -t signalsense-backend .
FROM python:3.14-slim

# Shared libraries the SUMO binaries link against (no display is needed)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libx11-6 libxext6 libxrender1 libgl1 libatomic1 libexpat1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt requirements-vision.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-vision.txt

COPY camp_crl camp_crl
COPY configs configs
# YOLOX by Megvii (Apache-2.0); the build fails if the file ever changes
ADD --checksum=sha256:c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d \
    https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx models/yolox_nano.onnx
COPY sumo sumo
# Saved results; entrypoint.sh copies them into the runs volume on start
ADD deploy/seed.tar.gz seed/
COPY deploy/entrypoint.sh /entrypoint.sh

# Build the road network now, so a broken SUMO install fails the build and not the first visitor
RUN python -c "from camp_crl.sim.network import build_network; build_network()" \
 && sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh \
 && chmod 644 models/yolox_nano.onnx \
 && useradd --create-home app && mkdir runs && chown -R app:app runs configs sumo/build
USER app
VOLUME /app/runs
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
ENTRYPOINT ["/entrypoint.sh"]
# One worker only: the live simulation is held in this process's memory
CMD ["python", "-m", "uvicorn", "camp_crl.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
