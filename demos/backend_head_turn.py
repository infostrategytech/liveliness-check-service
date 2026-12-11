"""Local diagnostic camera client; no browser movement logic or final liveness verdict."""

import argparse
import json
import time

import cv2
import requests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("code", choices=["TURN_LEFT", "TURN_RIGHT"])
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--url", default="http://127.0.0.1:8000/api/demo/liveness/guidance")
    args = p.parse_args()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise SystemExit("Camera unavailable. Run on a machine with camera access.")
    history = []
    start = time.monotonic()
    try:
        print("Face forward first, then follow server instructions. Ctrl+C to stop.")
        while time.monotonic() - start < 30 and len(history) < 45:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera read failed")
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            t = round((time.monotonic() - start) * 1000)
            response = requests.post(
                args.url,
                files={"frame": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
                data={"code": args.code, "trace": json.dumps(history), "t_ms": t},
                timeout=10,
            )
            response.raise_for_status()
            out = response.json()
            movement = out.get("movement")
            diag = out.get("challenge_diagnostics", {})
            print(
                json.dumps(
                    {
                        "t_ms": t,
                        "camera_yaw": (movement or {}).get("yaw_camera"),
                        "yaw": (movement or {}).get("yaw"),
                        "reason": out.get("reason_code") or out.get("face_assessment", {}).get("reason_code"),
                        "baseline": diag.get("baseline"),
                        "relative_yaw": diag.get("relative_value"),
                        "phase": diag.get("phase"),
                        "instruction": out.get("user_message"),
                    }
                ),
                flush=True,
            )
            if out.get("movement_complete"):
                print("Backend movement confirmed (advisory only).")
                return
            if movement:
                history.append({"t_ms": t, **movement})
            if out.get("reason_code") in ("NEUTRAL_NOT_STABLE", "FRAME_GAP_TOO_LARGE", "INVALID_TIMESTAMPS"):
                history.clear()
            time.sleep(0.12)
        print("No movement confirmation in this attempt.")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
