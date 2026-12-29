FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --upgrade pip wheel \
    && pip install -r requirements.txt \
    && pip check

RUN python -c "import pkg_resources; print('PKG_RESOURCES_OK')"

RUN python -c "import importlib.util; assert importlib.util.find_spec('tensorflow') is None, 'Full TensorFlow must not be installed'"

RUN python -c "from tflite_runtime.interpreter import Interpreter; from basic_pitch.inference import Model, predict; print('RUNTIME_OK')"

COPY app ./app

EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]