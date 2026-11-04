# Lightweight image for the Gradio ASR demo UI (no GPU / torch needed:
# it only forwards audio files to the SLAM-LLM endpoint)
FROM python:3.11-slim

RUN python3 -m pip install --no-cache-dir \
        gradio==4.44.1 \
        "huggingface_hub<1.0" \
        "pydantic<2.11" \
        requests

WORKDIR /app
COPY ./app.py /app/app.py

EXPOSE 7860

CMD ["python3", "app.py"]
