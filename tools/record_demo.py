"""Record the guided demo to a video file.

Not part of the application, and not part of ``requirements.txt``. This is a
one-off authoring tool: run it when the demo copy changes, commit the result,
and forget about it. It needs ``playwright`` and ``ffmpeg``, neither of which
the agent itself depends on::

    pip install playwright && python -m playwright install chromium
    python tools/record_demo.py

What it does, and why this way
------------------------------
It starts the real handler on a local socket, opens the real page in a real
browser, and clicks the real demo button. Nothing is staged: the requests in
the video are answered by the agent at record time, so the video cannot show
behaviour the code does not have.

Narration is muted during the recording. The page's step timings wait on both
a timer and the speech synthesis, so leaving voice on would make the recording
depend on how fast a particular machine's TTS engine speaks. Muted, the floors
govern and the recording is reproducible. The captions carry the narration,
and the live page still speaks.

``HELPDESK_DETERMINISTIC`` is set so the recording shows the template drafter.
A model-written reply would differ run to run, and a demo video that does not
match what a visitor sees is worse than no video.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import threading
from http.server import HTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

PORT = 8231
# public/ rather than anywhere else: Vercel matches static files before the
# catch-all rewrite in vercel.json, so a file here is served directly and
# never reaches the function.
OUT_DIR = REPO_ROOT / "public"
RAW_DIR = REPO_ROOT / "public" / "_raw"
MP4 = OUT_DIR / "demo.mp4"
POSTER = OUT_DIR / "demo-poster.jpg"

#: Generous ceiling. The script waits for the demo's own completion signal and
#: only falls back to this if the page never reaches it.
MAX_WAIT_MS = 180_000


def _serve() -> HTTPServer:
    """Start the real request handler on a local socket."""
    os.environ["HELPDESK_DETERMINISTIC"] = "1"
    os.environ.setdefault("HELPDESK_WRITABLE_ROOT", "/tmp")

    spec = importlib.util.spec_from_file_location(
        "apiindex", REPO_ROOT / "api" / "index.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    server = HTTPServer(("127.0.0.1", PORT), module.handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def _record() -> Path:
    from playwright.sync_api import sync_playwright

    if RAW_DIR.exists():
        shutil.rmtree(RAW_DIR)
    RAW_DIR.mkdir(parents=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(
            viewport={"width": 1280, "height": 860},
            device_scale_factor=2,
            record_video_dir=str(RAW_DIR),
            record_video_size={"width": 1280, "height": 860},
        )
        # Remove the speech API before any page script runs, rather than
        # clicking the mute control: that control lives inside the caption
        # bar, which is hidden until the demo starts. This also exercises the
        # page's no-synthesis path, which is what a visitor on a browser
        # without TTS gets.
        context.add_init_script(
            "Object.defineProperty(window, 'speechSynthesis', "
            "{ get: () => undefined });"
            # Hide the embedded player: the page now carries the video this
            # script produces, and filming it would nest last run's recording
            # inside this one.
            "document.addEventListener('DOMContentLoaded', () => {"
            "  const v = document.querySelector('.demo-video');"
            "  if (v) { v.style.display = 'none'; }"
            "});"
        )

        page = context.new_page()
        page.goto(f"http://127.0.0.1:{PORT}/", wait_until="load")
        page.wait_for_timeout(800)

        page.click("#playDemo")

        # The demo re-enables its own button when it finishes. Waiting on that
        # is exact; a fixed sleep would either truncate the ending or pad the
        # video with dead air every time the copy changed.
        page.wait_for_function(
            "() => !document.getElementById('playDemo').disabled",
            timeout=MAX_WAIT_MS,
        )
        page.wait_for_timeout(3200)  # let the closing caption sit

        video = page.video
        assert video is not None, "playwright recorded no video"
        context.close()
        browser.close()
        return Path(video.path())


def _encode(raw: Path) -> None:
    OUT_DIR.mkdir(exist_ok=True)

    # H.264 + faststart: plays inline everywhere, including iOS Safari, which
    # a raw webm does not. yuv420p for the same reason -- some decoders reject
    # the 4:4:4 that the capture can produce.
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw),
            "-vf", "scale=1280:-2",
            "-c:v", "libx264", "-preset", "slow", "-crf", "30",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-an", str(MP4),
        ],
        check=True,
        capture_output=True,
    )

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(MP4), "-ss", "00:00:02", "-vframes", "1",
         "-vf", "scale=1280:-2", "-q:v", "4", str(POSTER)],
        check=True,
        capture_output=True,
    )


def main() -> int:
    server = _serve()
    try:
        raw = _record()
    finally:
        server.shutdown()

    _encode(raw)
    shutil.rmtree(RAW_DIR, ignore_errors=True)

    print(f"video  {MP4.relative_to(REPO_ROOT)}  {MP4.stat().st_size / 1e6:.2f} MB")
    print(f"poster {POSTER.relative_to(REPO_ROOT)}  {POSTER.stat().st_size / 1e3:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
