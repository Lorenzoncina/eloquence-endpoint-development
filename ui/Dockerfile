# Lightweight image for the Gradio ASR demo UI (no GPU / torch needed:
# it only forwards audio files to the SLAM-LLM endpoint)
FROM python:3.11-slim

# Pin the whole web stack to versions contemporary with gradio 4.44.1:
# newer huggingface_hub / starlette / pydantic releases break it
RUN python3 -m pip install --no-cache-dir \
        gradio==4.44.1 \
        huggingface_hub==0.25.2 \
        fastapi==0.115.0 \
        starlette==0.38.6 \
        pydantic==2.9.2 \
        jinja2==3.1.4 \
        uvicorn==0.30.6 \
        requests

WORKDIR /app
COPY ./app.py /app/app.py

ENV GRADIO_ANALYTICS_ENABLED=False

EXPOSE 7860

CMD ["python3", "app.py"]
