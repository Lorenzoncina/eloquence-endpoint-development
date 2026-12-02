"""
ATLAS entrypoint: download the MEUSLI weights from the DigitalHub catalog, then start the API.

On ATLAS every run gets its own fresh volume, so the weights cannot be pre-loaded by a
separate job: the serving container fetches them itself at startup. Files already present
(e.g. after a container restart within the same run) are not downloaded again.

Environment variables:
    LLM_ARTIFACT, ENCODER_ARTIFACT, PROJECTOR_ARTIFACT
        artifact keys (store://...) or names (resolved in PROJECT_NAME, latest version)
    LLM_PATH, SPEECH_ENCODER_PATH, PROJECTOR_CKPT_PATH
        local destinations, same variables read by slam_llm_api.py.
        NOTE: the SDK treats a destination with a dot in its last component as a FILE,
        so the LLM folder must be e.g. /models/eurollm, not /models/eurollm-1.7b.
    PROJECT_NAME  (set by the platform)
"""
import logging
import os
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s fetch_weights: %(message)s")
log = logging.getLogger("fetch_weights")

API = "/app/slam_llm_api.py"

# (artifact env var, destination env var, is_folder)
WEIGHTS = [
    ("LLM_ARTIFACT", "LLM_PATH", True),
    ("ENCODER_ARTIFACT", "SPEECH_ENCODER_PATH", False),
    ("PROJECTOR_ARTIFACT", "PROJECTOR_CKPT_PATH", False),
]


def already_there(dst: Path, is_folder: bool) -> bool:
    if is_folder:
        return (dst / ".download-complete").exists()
    return dst.is_file() and dst.stat().st_size > 0


def main() -> None:
    import digitalhub as dh

    project = os.environ.get("PROJECT_NAME")

    for art_var, dst_var, is_folder in WEIGHTS:
        identifier = os.environ[art_var]
        dst = Path(os.environ[dst_var])

        if is_folder and dst.suffix:
            sys.exit(f"{dst_var}={dst} contains a dot: the SDK would treat it as a file. "
                     f"Use a folder name without dots (e.g. /models/eurollm).")
        if not is_folder and not dst.suffix:
            sys.exit(f"{dst_var}={dst} needs a file extension (e.g. .pt) to be downloaded as a file.")

        if already_there(dst, is_folder):
            log.info("%s already present, skipping", dst)
            continue

        log.info("downloading %s -> %s", identifier, dst)
        t0 = time.time()
        if identifier.startswith("store://"):
            artifact = dh.get_artifact(identifier)
        else:
            artifact = dh.get_artifact(identifier, project=project)
        artifact.download(destination=str(dst), overwrite=True)
        if is_folder:
            (dst / ".download-complete").touch()
        log.info("done %s in %.0fs", dst, time.time() - t0)

    log.info("weights ready, starting %s", API)
    sys.stdout.flush()
    os.chdir(os.path.dirname(API))
    os.execvp(sys.executable, [sys.executable, API])


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # names only (never values) of the auth-related variables, to debug credentials
        present = sorted(k for k in os.environ if k.startswith(("DHCORE_", "AWS_", "S3_")))
        log.exception("failed to fetch weights; auth-related env vars present: %s", present)
        sys.exit(1)
