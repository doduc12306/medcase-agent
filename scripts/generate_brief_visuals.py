"""Generate minimalist architecture diagram and crisp UI screenshots for docs/TECHNICAL_BRIEF_FOR_SLIDES.md."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "docs" / "images"
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def draw_architecture_diagram(out_path: Path) -> None:
    """Minimalist 4-stage pipeline diagram following sentence-case, zero-filler figure guidelines."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    fig, ax = plt.subplots(figsize=(13.0, 3.85), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 3.85)
    ax.axis("off")

    # Subtle title (sentence case, centered)
    ax.text(
        6.5, 3.55,
        "Case-level diagnostic pipeline (on-premise GPU server)",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#171717",
    )

    stages = [
        (
            "Metadata scan",
            [
                "- De-identified history",
                "- Study manifest only",
                "- Zero pixels loaded",
                "- PDPO Cap. 486 check",
            ],
            "#FAFAFA", "#D8D8D8", "#171717",
        ),
        (
            "Selective retrieval",
            [
                "- Qwen3-8B planner",
                "- PA -> Lateral, CT, H&E",
                "- Skips unrelated exams",
                "- FastMCP tool routing",
            ],
            "#FAFAFA", "#D8D8D8", "#171717",
        ),
        (
            "Cross-modal verification",
            [
                "- MedGemma + DenseNet",
                "- MedSAM ROI highlight",
                "- BiomedCLIP scoring",
                "- Modality hierarchy",
            ],
            "#F2F6FC", "#B8CEF0", "#1A4D9E",
        ),
        (
            "Physician sign-off",
            [
                "- Cited [E1]-[E3] draft",
                "- Conflict gate (HTTP 403)",
                "- Editable impression",
                "- Bilingual PDF + QR",
            ],
            "#FAFAFA", "#171717", "#171717",
        ),
    ]

    box_w = 2.74
    box_h = 2.18
    gap = 0.42
    start_x = (13.0 - (4 * box_w + 3 * gap)) / 2
    y0 = 0.96

    for idx, (title, bullets, bg, edge, title_col) in enumerate(stages):
        x = start_x + idx * (box_w + gap)
        rect = FancyBboxPatch(
            (x, y0), box_w, box_h,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=bg, edgecolor=edge, linewidth=1.25 if idx < 3 else 1.5,
        )
        ax.add_patch(rect)

        # Centered neutral technical title
        ax.text(
            x + box_w / 2, y0 + box_h - 0.30,
            title, ha="center", va="center",
            fontsize=10.0, fontweight="bold", color=title_col,
        )
        # Subtle divider line under title
        ax.plot(
            [x + 0.18, x + box_w - 0.18],
            [y0 + box_h - 0.54, y0 + box_h - 0.54],
            color="#E6E6E6" if idx != 2 else "#D4E2F7", linewidth=0.9,
        )
        # Left-aligned bullets
        for b_i, line in enumerate(bullets):
            ax.text(
                x + 0.18, y0 + box_h - 0.84 - b_i * 0.34,
                line, ha="left", va="center",
                fontsize=8.9, color="#333333",
            )

        # Connector arrow to next stage
        if idx < len(stages) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + box_w + 0.06, y0 + box_h / 2),
                    (x + box_w + gap - 0.06, y0 + box_h / 2),
                    arrowstyle="-|>,head_length=5.5,head_width=3.5",
                    color="#555555", linewidth=1.3,
                )
            )

    # Bottom conclusion bar (genuine architectural outcome)
    ax.text(
        6.5, 0.36,
        "=> Local LAN deployment on 1x 16 GB GPU (11.5 GB peak VRAM); zero patient data leaves the hospital network",
        ha="center", va="center", fontsize=9.2, color="#4A4A4A",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http(url: str, timeout: float = 20.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for {url}")


async def _cdp_capture_ui(base_url: str, out_dir: Path) -> None:
    import websockets

    cdp_port = _free_port()
    user_data = Path(tempfile.mkdtemp(prefix="edge_cdp_"))
    edge_proc = subprocess.Popen(
        [
            str(EDGE_EXE),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--hide-scrollbars",
            f"--remote-debugging-port={cdp_port}",
            f"--user-data-dir={user_data}",
            "--window-size=1440,900",
            base_url,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_http(f"http://127.0.0.1:{cdp_port}/json", timeout=15.0)
        ws_url = None
        for _ in range(30):
            with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json", timeout=2.0) as r:
                pages = json.loads(r.read().decode("utf-8"))
            for p in pages:
                if p.get("type") == "page" and p.get("webSocketDebuggerUrl"):
                    ws_url = p["webSocketDebuggerUrl"]
                    break
            if ws_url:
                break
            await asyncio.sleep(0.2)
        if not ws_url:
            raise RuntimeError("Could not attach to headless Edge page target.")

        async with websockets.connect(ws_url, max_size=50 * 1024 * 1024) as ws:
            seq = 0

            async def send(method: str, params: dict | None = None) -> dict:
                nonlocal seq
                seq += 1
                mid = seq
                await ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == mid:
                        if "error" in msg:
                            raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                        return msg.get("result", {})

            async def eval_js(expr: str):
                res = await send("Runtime.evaluate", {"expression": expr, "awaitPromise": True, "returnByValue": True})
                return res.get("result", {}).get("value")

            async def wait_for(predicate_js: str, timeout: float = 15.0) -> None:
                t0 = time.time()
                while time.time() - t0 < timeout:
                    if await eval_js(predicate_js):
                        return
                    await asyncio.sleep(0.2)
                raise RuntimeError(f"Timeout waiting for condition: {predicate_js}")

            async def shot(filename: str) -> None:
                await eval_js("(() => { const el = document.getElementById('toast'); if (el) el.style.display = 'none'; })()")
                await asyncio.sleep(0.25)
                res = await send("Page.captureScreenshot", {"format": "png"})
                raw = base64.b64decode(res["data"])
                p = out_dir / filename
                p.write_bytes(raw)
                print(f"[OK] Saved {p} ({len(raw)//1024} KB)")

            await send("Page.enable")
            await send("Runtime.enable")
            await send("Emulation.setDeviceMetricsOverride", {
                "width": 1440,
                "height": 900,
                "deviceScaleFactor": 2,
                "mobile": False,
            })

            await send("Page.navigate", {"url": base_url})
            await wait_for("Boolean(document.querySelector('.wl-item')) && document.fonts.status === 'loaded'")
            await asyncio.sleep(0.4)

            # 1) Home Worklist screenshot
            await shot("ui_worklist.png")

            # 2) Open CASE-001, click Analyze case, wait for PA CXR canvas & Findings
            await eval_js("document.querySelector('[data-open-case=\"CASE-001\"]').click()")
            await wait_for("Boolean(document.querySelector('#filmEmpty [data-act=\"analyze\"]'))")
            await eval_js("document.querySelector('#filmEmpty [data-act=\"analyze\"]').click()")
            await wait_for("Boolean(document.querySelector('#thumbs .etab')) && document.getElementById('viewerCanvas').style.display === 'block'")
            await asyncio.sleep(0.6)
            await shot("ui_case1_imaging.png")

            # 3) Open CASE-003 (Cross-modal conflict), click Analyze case, switch to Report tab
            await eval_js("document.querySelector('[data-select-case=\"CASE-003\"]').click()")
            await wait_for("Boolean(document.querySelector('#filmEmpty [data-act=\"analyze\"]'))")
            await eval_js("document.querySelector('#filmEmpty [data-act=\"analyze\"]').click()")
            await wait_for("Boolean(document.querySelector('.openbar.conflict'))")
            await asyncio.sleep(0.4)
            await eval_js("document.getElementById('mrep').click()")
            await wait_for("Boolean(document.getElementById('conflictNoteIn'))")
            await asyncio.sleep(0.4)
            await shot("ui_case3_conflict.png")
    finally:
        edge_proc.terminate()
        try:
            edge_proc.wait(timeout=5)
        except Exception:
            edge_proc.kill()
        shutil.rmtree(user_data, ignore_errors=True)


def capture_ui_screenshots(out_dir: Path) -> None:
    if not EDGE_EXE.exists():
        raise FileNotFoundError(f"Microsoft Edge not found at {EDGE_EXE}")
    port = _free_port()
    tmp_state = Path(tempfile.mkdtemp(prefix="medcase_shot_"))
    env = os.environ.copy()
    env["RUNTIME_MODE"] = "mock"
    env["APP_NAME"] = "<Name>"
    env["AUDIT_LOG_DIR"] = str(tmp_state / "audit_logs")
    env["REPLAY_CACHE_DIR"] = str(tmp_state / "replay_cache")
    srv = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.api.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        _wait_http(f"{base_url}/api/health", timeout=20.0)
        asyncio.run(_cdp_capture_ui(base_url, out_dir))
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()
        shutil.rmtree(tmp_state, ignore_errors=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    draw_architecture_diagram(OUT_DIR / "architecture_flow.png")
    capture_ui_screenshots(OUT_DIR)


if __name__ == "__main__":
    main()
