import os
import uuid
import logging

import gradio as gr
import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Config ---
# Inside docker compose the API is reachable through its service name
API_URL = os.getenv("API_URL", "http://whisper:8080/v1/transcribe")
TEST_AUDIO_DIR = os.getenv("TEST_AUDIO_DIR", "/test_audio")
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus")
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "300"))


def list_test_audio():
    if not os.path.isdir(TEST_AUDIO_DIR):
        logger.warning(f"Test audio dir not found: {TEST_AUDIO_DIR}")
        return []
    return sorted(
        f for f in os.listdir(TEST_AUDIO_DIR)
        if f.lower().endswith(AUDIO_EXTENSIONS)
    )


def refresh_choices():
    files = list_test_audio()
    return gr.update(choices=files, value=files[0] if files else None)


def preview_audio(filename):
    if not filename:
        return None
    return os.path.join(TEST_AUDIO_DIR, filename)


def transcribe(filename):
    if not filename:
        return "Please select an audio file."

    path = os.path.join(TEST_AUDIO_DIR, filename)
    key = f"gradio-{uuid.uuid4()}"

    try:
        with open(path, "rb") as f:
            response = requests.post(
                API_URL,
                data={"key": key},
                files={"file": (filename, f)},
                timeout=REQUEST_TIMEOUT,
            )
        response.raise_for_status()
        return response.json().get("transcription", "<ERROR: empty response>")
    except requests.exceptions.ConnectionError:
        return f"<ERROR: cannot reach the ASR endpoint at {API_URL}. Is the model still loading?>"
    except Exception as e:
        logger.error(f"Transcription request failed: {e}", exc_info=True)
        return f"<ERROR: {e}>"


# --- UI ---
with gr.Blocks(title="SLAM-LLM ASR Demo") as demo:
    gr.Markdown("# SLAM-LLM ASR Demo\nSelect a test audio file and run the transcription.")

    initial_files = list_test_audio()

    with gr.Row():
        with gr.Column():
            with gr.Row():
                audio_dropdown = gr.Dropdown(
                    choices=initial_files,
                    value=initial_files[0] if initial_files else None,
                    label="Test audio file",
                    scale=4,
                )
                refresh_btn = gr.Button("Refresh", scale=1)
            audio_player = gr.Audio(
                value=preview_audio(initial_files[0]) if initial_files else None,
                type="filepath",
                label="Preview",
                interactive=False,
            )
            transcribe_btn = gr.Button("Transcribe", variant="primary")
        with gr.Column():
            output_text = gr.Textbox(label="Transcription", lines=8)

    refresh_btn.click(refresh_choices, outputs=audio_dropdown)
    audio_dropdown.change(preview_audio, inputs=audio_dropdown, outputs=audio_player)
    transcribe_btn.click(transcribe, inputs=audio_dropdown, outputs=output_text)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("GRADIO_PORT", "7860")),
        allowed_paths=[TEST_AUDIO_DIR],
    )
