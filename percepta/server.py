"""FastAPI app: a WebSocket that streams annotated frames + a live dashboard.

* ``GET /``   -> a single-file, self-contained HTML/JS dashboard themed to the
  Percepta palette.  It opens a WebSocket, draws the annotated frame on a
  ``<canvas>`` and renders live analytics tiles.
* ``GET /health`` -> simple readiness probe.
* ``WS  /ws``  -> streams ``{frame, tracks, zones, line, events, fps}`` messages,
  where ``frame`` is a base64 JPEG.

With the default ``MockDetector`` + synthetic source the whole thing runs
end-to-end with no ML dependencies.  OpenCV is imported lazily inside the
pipeline, so importing this module stays light.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Sequence

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from .detect import build_detector
from .pipeline import (
    Pipeline,
    draw_overlays,
    encode_jpeg_base64,
    make_source,
    result_to_json,
)
from .track import Tracker


@dataclass
class ServerConfig:
    """Runtime configuration for the streaming pipeline."""

    source: str = "synthetic"
    backend: str = "mock"
    width: int = 640
    height: int = 480
    fps: float = 20.0
    max_frames: int | None = None
    num_objects: int = 4
    zones: dict[str, Sequence[Sequence[float]]] | None = None
    line: tuple[Sequence[float], Sequence[float]] | None = None


def _default_scene(cfg: ServerConfig) -> tuple[dict, tuple]:
    """A demo zone + counting line sized to the frame, for the mock stream."""
    w, h = cfg.width, cfg.height
    zones = {
        "zone_a": [
            [int(w * 0.06), int(h * 0.10)],
            [int(w * 0.40), int(h * 0.10)],
            [int(w * 0.40), int(h * 0.90)],
            [int(w * 0.06), int(h * 0.90)],
        ]
    }
    line = ([int(w * 0.62), int(h * 0.05)], [int(w * 0.62), int(h * 0.95)])
    return zones, line


def _build_pipeline(cfg: ServerConfig) -> tuple[Pipeline, dict, tuple]:
    zones = cfg.zones
    line = cfg.line
    if zones is None or line is None:
        dz, dl = _default_scene(cfg)
        zones = zones or dz
        line = line or dl

    detector_kwargs = {}
    if cfg.backend in ("mock", "synthetic"):
        detector_kwargs = dict(
            num_objects=cfg.num_objects, width=cfg.width, height=cfg.height
        )
    detector = build_detector(cfg.backend, **detector_kwargs)
    tracker = Tracker(iou_threshold=0.3, max_age=30, n_init=3)
    pipeline = Pipeline(
        detector,
        tracker,
        zones=zones,
        line=line,
        heatmap_size=(cfg.width, cfg.height),
        fps=cfg.fps,
    )
    return pipeline, zones, line


def create_app(config: ServerConfig | None = None) -> FastAPI:
    """Create the FastAPI application bound to ``config`` (defaults = mock)."""
    cfg = config or ServerConfig()
    app = FastAPI(title="Percepta", version="0.1.0")
    app.state.config = cfg

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return DASHBOARD_HTML

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "backend": cfg.backend, "source": cfg.source}

    @app.websocket("/ws")
    async def stream(ws: WebSocket) -> None:
        await ws.accept()
        pipeline, zones, line = _build_pipeline(cfg)
        source = make_source(
            cfg.source,
            max_frames=cfg.max_frames,
            width=cfg.width,
            height=cfg.height,
        )
        frame_period = 1.0 / cfg.fps if cfg.fps > 0 else 0.0
        last = time.perf_counter()
        try:
            for frame in source:
                result = pipeline.process(frame)
                annotated = draw_overlays(frame, result, zones=zones, line=line)
                payload = result_to_json(result)
                payload["image"] = encode_jpeg_base64(annotated)

                now = time.perf_counter()
                payload["fps"] = round(1.0 / max(now - last, 1e-6), 1)
                last = now

                await ws.send_json(payload)
                if frame_period:
                    await asyncio.sleep(frame_period)
        except WebSocketDisconnect:
            return
        except Exception:  # pragma: no cover - client closed mid-stream
            return
        finally:
            try:
                await ws.close()
            except RuntimeError:
                pass

    return app


# Module-level app so ``uvicorn percepta.server:app`` just works.
app = create_app()


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Percepta &middot; Live Perception</title>
<style>
  :root{
    --bg:#0B0E14; --bg2:#0F1420; --panel:#111827; --hair:#1B2536;
    --violet:#7C3AED; --violet2:#8B5CF6; --cyan:#22D3EE; --cyan2:#06B6D4;
    --text:#E5E7EB; --muted:#9FB3C8;
  }
  *{box-sizing:border-box}
  body{
    margin:0;background:radial-gradient(1200px 600px at 15% -10%,rgba(124,58,237,.18),transparent 60%),
      radial-gradient(1000px 500px at 100% 110%,rgba(6,182,212,.16),transparent 60%),
      linear-gradient(180deg,var(--bg),var(--bg2));
    color:var(--text);font-family:'Segoe UI',system-ui,-apple-system,Helvetica,Arial,sans-serif;
    min-height:100vh;
  }
  header{padding:22px 26px 10px;display:flex;align-items:center;gap:14px;flex-wrap:wrap}
  .logo{font-weight:800;letter-spacing:3px;font-size:22px;
    background:linear-gradient(90deg,var(--violet2),var(--cyan));
    -webkit-background-clip:text;background-clip:text;color:transparent}
  .tag{color:var(--muted);font-size:13px;letter-spacing:2px}
  .status{margin-left:auto;display:flex;align-items:center;gap:8px;font-size:13px;color:var(--muted)}
  .dot{width:9px;height:9px;border-radius:50%;background:#64748b;box-shadow:0 0 0 0 rgba(34,211,238,.5)}
  .dot.live{background:var(--cyan);animation:pulse 1.6s infinite}
  @keyframes pulse{0%{box-shadow:0 0 0 0 rgba(34,211,238,.45)}70%{box-shadow:0 0 0 8px rgba(34,211,238,0)}100%{box-shadow:0 0 0 0 rgba(34,211,238,0)}}
  main{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:18px;padding:8px 26px 30px}
  @media(max-width:880px){main{grid-template-columns:1fr}}
  .stage{position:relative;border:1px solid var(--hair);border-radius:16px;overflow:hidden;
    background:var(--panel);box-shadow:0 20px 60px rgba(0,0,0,.45)}
  canvas{display:block;width:100%;height:auto;background:#05070c}
  .side{display:flex;flex-direction:column;gap:14px}
  .card{border:1px solid var(--hair);border-radius:14px;background:linear-gradient(180deg,rgba(17,24,39,.9),rgba(15,20,32,.9));padding:14px 16px}
  .card h3{margin:0 0 10px;font-size:12px;letter-spacing:2px;color:var(--muted);text-transform:uppercase;font-weight:700}
  .kpis{display:grid;grid-template-columns:1fr 1fr;gap:10px}
  .kpi{border:1px solid var(--hair);border-radius:12px;padding:10px 12px;background:rgba(11,14,20,.6)}
  .kpi .v{font-size:26px;font-weight:800;background:linear-gradient(90deg,var(--violet2),var(--cyan));
    -webkit-background-clip:text;background-clip:text;color:transparent;line-height:1}
  .kpi .l{font-size:11px;color:var(--muted);letter-spacing:1px;margin-top:4px}
  .row{display:flex;justify-content:space-between;font-size:13px;padding:6px 0;border-bottom:1px dashed var(--hair)}
  .row:last-child{border-bottom:none}
  .row b{color:var(--cyan)}
  .events{max-height:180px;overflow:auto;font-size:12px;color:var(--muted);font-family:ui-monospace,Menlo,Consolas,monospace}
  .events div{padding:3px 0;border-bottom:1px solid rgba(27,37,54,.5)}
  .legend{display:flex;gap:14px;font-size:11px;color:var(--muted);padding:10px 16px}
  .legend span{display:inline-flex;align-items:center;gap:6px}
  .swatch{width:12px;height:3px;border-radius:2px}
  footer{color:var(--muted);font-size:12px;text-align:center;padding:6px 0 24px;letter-spacing:1px}
</style>
</head>
<body>
  <header>
    <div class="logo">PERCEPTA</div>
    <div class="tag">REAL-TIME MULTI-OBJECT PERCEPTION</div>
    <div class="status"><span id="dot" class="dot"></span><span id="statusText">connecting&hellip;</span></div>
  </header>
  <main>
    <div>
      <div class="stage"><canvas id="view" width="640" height="480"></canvas></div>
      <div class="legend">
        <span><span class="swatch" style="background:#22D3EE"></span>track box</span>
        <span><span class="swatch" style="background:#7C3AED"></span>zone</span>
        <span><span class="swatch" style="background:#8B5CF6"></span>counting line</span>
      </div>
    </div>
    <div class="side">
      <div class="card">
        <h3>Live Metrics</h3>
        <div class="kpis">
          <div class="kpi"><div class="v" id="kTracks">0</div><div class="l">ACTIVE TRACKS</div></div>
          <div class="kpi"><div class="v" id="kFps">0</div><div class="l">FPS</div></div>
          <div class="kpi"><div class="v" id="kCross">0</div><div class="l">CROSSINGS</div></div>
          <div class="kpi"><div class="v" id="kFrame">0</div><div class="l">FRAME</div></div>
        </div>
      </div>
      <div class="card">
        <h3>Line Crossings</h3>
        <div class="row"><span>Direction A&rarr;B</span><b id="lineAB">0</b></div>
        <div class="row"><span>Direction B&rarr;A</span><b id="lineBA">0</b></div>
      </div>
      <div class="card" id="zoneCard">
        <h3>Zone Occupancy</h3>
        <div id="zones"></div>
      </div>
      <div class="card">
        <h3>Event Log</h3>
        <div class="events" id="events"></div>
      </div>
    </div>
  </main>
  <footer>Percepta &middot; detect &bull; track &bull; count &bull; analyze</footer>
<script>
(function(){
  const canvas = document.getElementById('view');
  const ctx = canvas.getContext('2d');
  const img = new Image();
  const $ = id => document.getElementById(id);
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(proto + '://' + location.host + '/ws');

  ws.onopen = () => { $('dot').classList.add('live'); $('statusText').textContent = 'live stream'; };
  ws.onclose = () => { $('dot').classList.remove('live'); $('statusText').textContent = 'stream ended'; };
  ws.onerror = () => { $('statusText').textContent = 'connection error'; };

  ws.onmessage = (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch(e){ return; }

    if (msg.image){
      img.onload = () => {
        if (canvas.width !== img.width || canvas.height !== img.height){
          canvas.width = img.width; canvas.height = img.height;
        }
        ctx.drawImage(img, 0, 0);
      };
      img.src = 'data:image/jpeg;base64,' + msg.image;
    }

    $('kTracks').textContent = (msg.tracks || []).length;
    $('kFps').textContent = msg.fps != null ? msg.fps : '0';
    $('kFrame').textContent = msg.frame != null ? msg.frame : '0';
    if (msg.line){
      $('lineAB').textContent = msg.line.ab;
      $('lineBA').textContent = msg.line.ba;
      $('kCross').textContent = msg.line.total;
    }

    if (msg.zones){
      const box = $('zones'); box.innerHTML = '';
      const keys = Object.keys(msg.zones);
      if (!keys.length){ box.innerHTML = '<div class="row"><span>no zones</span><b>-</b></div>'; }
      keys.forEach(k => {
        const d = document.createElement('div'); d.className = 'row';
        d.innerHTML = '<span>' + k + '</span><b>' + msg.zones[k] + '</b>';
        box.appendChild(d);
      });
    }

    if (msg.events && msg.events.length){
      const log = $('events');
      msg.events.forEach(e => {
        const d = document.createElement('div');
        d.textContent = '[f' + msg.frame + '] track #' + e.track_id + ' crossed ' + e.direction;
        log.prepend(d);
      });
      while (log.childNodes.length > 40) log.removeChild(log.lastChild);
    }
  };
})();
</script>
</body>
</html>"""
