"""Runs DRIVEGUARD AI on a video file and saves the detections (command-line version).

Usage:
    python analyze_video.py "C:\\path\\to\\video.mp4"
    python analyze_video.py video.mp4 --calibrate-seconds 0 --show
"""
import argparse
import os

import cv2

from detector import DriverAnalyzer
from video_engine import TYPES, run_analysis


def main():
    parser = argparse.ArgumentParser(description="Run DRIVEGUARD AI on a video file and save its detections.")
    parser.add_argument("video", help="path to the video file")
    parser.add_argument("--calibrate-seconds", type=float, default=3.0,
                        help="use the first N seconds (driver looking at the road) to calibrate; 0 = off")
    parser.add_argument("--mirror", action="store_true", help="flip the video left-right like the live view")
    parser.add_argument("--show", action="store_true", help="show a preview window (press q to stop)")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print("Video file not found:", args.video)
        return

    print("Loading the AI models...")
    analyzer = DriverAnalyzer()

    def show(t, frame, r, progress):
        if not args.show:
            return False
        cv2.putText(frame, f"t = {t:.1f}s", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("DRIVEGUARD AI - video analysis", frame)
        return (cv2.waitKey(1) & 0xFF) == ord("q")

    try:
        summary = run_analysis(args.video, analyzer, args.calibrate_seconds, args.mirror, show)
    finally:
        analyzer.close()
        cv2.destroyAllWindows()

    print(f"\nDone. {summary['frames']} frames ({summary['video_seconds']:.1f} s of video) in "
          f"{summary['processing_seconds']:.0f} s ({summary['processing_fps']:.1f} frames/s).")
    for etype in TYPES:
        items = [e for e in summary["events"] if e[0] == etype]
        print(f"  {etype:17s} {len(items)} events, {sum(e[2] - e[1] for e in items):.1f} s in total")
    print("Saved:")
    print("  ", summary["events_path"])
    print("  ", summary["frames_path"])
    print("  ", summary["run_path"])


if __name__ == "__main__":
    main()