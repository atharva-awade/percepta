"""Percepta command-line interface.

Examples
--------
Headless synthetic demo (no ML, no camera, no OpenCV needed)::

    python -m percepta --source synthetic --backend mock --max-frames 60

Webcam with a real YOLO model, showing an annotated window::

    python -m percepta --source webcam --backend yolo --show

Launch the live dashboard server::

    python -m percepta serve            # then open http://localhost:8000
"""

from __future__ import annotations

import argparse
import sys

from .detect import build_detector
from .pipeline import Pipeline, draw_overlays, make_source
from .track import Tracker

# NOTE: percepta.server (and therefore FastAPI) is imported lazily inside
# run_server() so the headless CLI runs with only NumPy installed.


def _default_scene(width: int, height: int):
    zones = {
        "zone_a": [
            [int(width * 0.06), int(height * 0.10)],
            [int(width * 0.40), int(height * 0.10)],
            [int(width * 0.40), int(height * 0.90)],
            [int(width * 0.06), int(height * 0.90)],
        ]
    }
    line = ([int(width * 0.62), int(height * 0.05)], [int(width * 0.62), int(height * 0.95)])
    return zones, line


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="percepta",
        description="Percepta - real-time multi-object perception engine.",
    )
    p.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=["run", "serve"],
        help="'run' processes a source; 'serve' starts the dashboard server.",
    )
    p.add_argument(
        "--source",
        default="synthetic",
        help="'synthetic', 'webcam', or a path to a video file.",
    )
    p.add_argument(
        "--backend",
        default="mock",
        choices=["mock", "yolo"],
        help="Detector backend ('mock' needs no ML deps).",
    )
    p.add_argument("--show", action="store_true", help="Display an annotated window (OpenCV).")
    p.add_argument("--max-frames", type=int, default=120, help="Stop after N frames (run mode).")
    p.add_argument("--width", type=int, default=640, help="Synthetic frame width.")
    p.add_argument("--height", type=int, default=480, help="Synthetic frame height.")
    p.add_argument("--fps", type=float, default=30.0, help="Target frame rate.")
    p.add_argument("--num-objects", type=int, default=4, help="Objects for the mock detector.")
    p.add_argument("--host", default="127.0.0.1", help="Server host (serve mode).")
    p.add_argument("--port", type=int, default=8000, help="Server port (serve mode).")
    p.add_argument("--weights", default="yolov8n.pt", help="YOLO weights (yolo backend).")
    return p


def run_headless(args) -> int:
    """Run detect -> track -> analyse over a source and print periodic stats."""
    detector_kwargs = {}
    if args.backend == "mock":
        detector_kwargs = dict(
            num_objects=args.num_objects, width=args.width, height=args.height
        )
    else:
        detector_kwargs = dict(weights=args.weights)
    detector = build_detector(args.backend, **detector_kwargs)

    zones, line = _default_scene(args.width, args.height)
    tracker = Tracker(iou_threshold=0.3, max_age=30, n_init=3)
    pipeline = Pipeline(detector, tracker, zones=zones, line=line, fps=args.fps)

    source = make_source(
        args.source, max_frames=args.max_frames, width=args.width, height=args.height
    )

    show = args.show
    cv2 = None
    if show:
        import cv2  # noqa: PLC0415

    total_crossings = 0
    processed = 0
    print(
        f"[percepta] backend={args.backend} source={args.source} "
        f"frames<= {args.max_frames}",
        flush=True,
    )
    try:
        for frame in source:
            result = pipeline.process(frame)
            processed += 1
            for ev in result.events:
                total_crossings += 1
                print(
                    f"[f{result.frame_index:04d}] event: track #{ev['track_id']} "
                    f"crossed {ev['direction']}",
                    flush=True,
                )
            if result.frame_index % 20 == 0:
                zone_str = ", ".join(f"{k}={v}" for k, v in result.zone_counts.items())
                print(
                    f"[f{result.frame_index:04d}] tracks={len(result.tracks)} "
                    f"crossings={result.line_total} zones[{zone_str}]",
                    flush=True,
                )
            if show:
                annotated = draw_overlays(frame, result, zones=zones, line=line)
                cv2.imshow("Percepta", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        if show and cv2 is not None:
            cv2.destroyAllWindows()

    print(
        f"[percepta] done: processed {processed} frames, "
        f"{total_crossings} line crossings, "
        f"{len(pipeline.dwell.frames)} unique tracks.",
        flush=True,
    )
    return 0


def run_server(args) -> int:
    """Start the uvicorn server hosting the dashboard + WebSocket."""
    try:
        import uvicorn  # noqa: PLC0415
    except ImportError:
        print("uvicorn is required for 'serve' (pip install 'uvicorn[standard]')", file=sys.stderr)
        return 1

    from .server import ServerConfig, create_app  # noqa: PLC0415

    cfg = ServerConfig(
        source=args.source,
        backend=args.backend,
        width=args.width,
        height=args.height,
        fps=args.fps,
        num_objects=args.num_objects,
    )
    app = create_app(cfg)
    print(f"[percepta] dashboard: http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "serve":
        return run_server(args)
    return run_headless(args)


if __name__ == "__main__":
    raise SystemExit(main())
