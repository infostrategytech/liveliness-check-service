"""Command line entry point: `liveness <command>`.

    liveness serve [--reload]                       run the API
    liveness models list|fetch|verify|pin [--only KEY ...]
    liveness evaluate face-match --pairs CSV --data-root DIR [--mlflow]
    liveness evaluate pad --samples CSV --data-root DIR
    liveness gates REPORT.json
    liveness drift [--task face_match|liveness] [--reference-days 28] [--current-days 7]
    liveness calibrate quality --data DIR --labels CSV [--target-frr 0.02] [--write]
    liveness init-secrets                           create local signing key, encryption key and API key
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
from pathlib import Path

from liveness_service.config.logging import configure_logging
from liveness_service.config.settings import get_settings


def _cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run("liveness_service.main:app", host=args.host, port=args.port, reload=args.reload,
                workers=1, proxy_headers=True, access_log=False)
    return 0


def _cmd_models(args) -> int:
    from liveness_service.registry import ModelFetcher, ModelRegistry

    s = get_settings()
    registry = ModelRegistry.load(s.MODEL_REGISTRY_PATH)
    if args.action == "list":
        for key, spec in registry.specs.items():
            present = registry.path_for(spec).is_file()
            print(f"{key:24} {spec.version:34} {'present' if present else 'MISSING':8} "
                  f"{'pinned' if spec.sha256 else 'unpinned':9} {spec.license}"
                  f"{'' if spec.commercial_use else '  [non-commercial]'}")
        return 0
    fetcher = ModelFetcher(registry, s.MODEL_REGISTRY_PATH, model_store_url=s.MODEL_STORE_URL or None)
    results = fetcher.run(keys=args.only, download=args.action in ("fetch", "pin"), pin=args.action == "pin",
                          skip_unavailable=args.action == "fetch")
    bad = 0
    for r in results:
        print(f"[{r.key}] {r.status} {r.sha256[:12] if r.sha256 else ''}")
        bad += r.status in ("mismatch",) or (args.action == "verify" and r.status == "missing")
    return 1 if bad else 0


def _candidate_threshold(value: str) -> float:
    threshold = float(value)
    if not -1 <= threshold <= 1:
        raise argparse.ArgumentTypeError("Candidate threshold must be between -1 and 1")
    return threshold


def _cmd_evaluate(args) -> int:
    import yaml

    from liveness_service.api.container import ServiceContainer
    from liveness_service.evaluation import FaceMatchEvaluator, PadEvaluator, ReportWriter

    s = get_settings()
    gates = yaml.safe_load(s.RELEASE_GATES_PATH.read_text())
    container = ServiceContainer(s)
    writer = ReportWriter(s.ARTIFACTS_DIR)
    if args.task == "face-match":
        ev = FaceMatchEvaluator(container.face_match, gates["face_match"], s.PROJECT_ROOT)
        scored = ev.score(ev.load_pairs(args.pairs), args.data_root)
        report = ev.report(scored, args.candidate_threshold or [0.40])
        out = writer.write("face_match", report["model_version"], report, ev.to_markdown(report), scored)
    else:
        ev = PadEvaluator(container.pad_model, gates["pad"], s.PROJECT_ROOT)
        report = ev.report(*ev.score(args.samples, args.data_root))
        out = writer.write("pad", report["model_version"], report)
    print(f"Report written to {out}")
    if getattr(args, "mlflow", False):
        import mlflow

        with mlflow.start_run(run_name=f"{report['task']}-{report['model_version']}"):
            mlflow.log_params({"model_version": report["model_version"], "git_commit": report["git_commit"]})
            flat = {k: v for k, v in {
                "fnmr_at_target_fmr": report.get("at_target_fmr", {}).get("fnmr"),
                "threshold": report.get("recommended_threshold"),
                "fta_rate": report.get("failure_to_acquire", {}).get("rate"),
                "bpcer_at_target_apcer": report.get("at_target_apcer", {}).get("bpcer"),
            }.items() if v is not None}
            mlflow.log_metrics(flat)
            mlflow.log_artifacts(str(out))
    return 0


def _cmd_gates(args) -> int:
    from liveness_service.evaluation import ReleaseGate

    result = ReleaseGate.from_file(get_settings().RELEASE_GATES_PATH).check(json.loads(args.report.read_text()))
    for f in result.failures:
        print(f"GATE FAILED: {f}")
    print("All gates passed." if result.passed else f"{len(result.failures)} gate(s) failed.")
    return 0 if result.passed else 1


def _cmd_drift(args) -> int:
    from dataclasses import asdict

    from liveness_service.monitoring.drift import DriftMonitor

    s = get_settings()
    report = DriftMonitor(args.log or s.PREDICTION_LOG_PATH).report(
        args.task, args.reference_days, args.current_days, args.model_version)
    print(json.dumps(asdict(report), indent=2))
    return 1 if report.level == "alert" else 0


def measure_quality(images, detector):
    """Quality metrics for each labelled image. Yields (row, metrics or None when the face is not found once)."""
    import numpy as np

    from liveness_service.core.image import load_rgb_image
    from liveness_service.core.types import QualityConfig
    from liveness_service.pipelines.quality.assessor import assess_quality

    for row, path in images:
        try:
            img = load_rgb_image(path)
        except Exception:  # unreadable file: counted, not fatal
            yield row, None
            continue
        faces = detector.detect(np.asarray(img, dtype=np.uint8))
        yield row, (assess_quality(img, faces[0].box, QualityConfig()) if len(faces) == 1 else None)


def _cmd_calibrate(args) -> int:
    from liveness_service.api.container import ServiceContainer
    from liveness_service.evaluation.calibration import calibrate_quality, read_labels, write_thresholds

    s = get_settings()
    rows = read_labels(args.labels)
    images = [(r, args.data / r["file"]) for r in rows]
    records, unusable = [], 0
    detector = ServiceContainer(s).face_detector
    for row, metrics in measure_quality(images, detector):
        if metrics is None:
            unusable += 1
            continue
        records.append({**row, "metrics": metrics})
    report = calibrate_quality(records, target_frr=args.target_frr, base=s.quality)
    if unusable:
        report.warnings.append(f"{unusable} image(s) skipped: unreadable, or not exactly one face found.")

    print(f"{'rule':22} {'previous':>9} {'new':>9} {'good FRR':>9} {'defect':>12} {'caught':>7}")
    for r in report.rules:
        caught = "n/a" if r["defect_caught"] is None else f"{r['defect_caught']:.1%}"
        print(f"{r['rule']:22} {r['previous']:>9} {r['threshold']:>9} {r['good_frr']:>9.1%} "
              f"{r['defect_label'] + ' (' + str(r['defect_n']) + ')':>12} {caught:>7}")
    print("\nFalse rejects of good frames by group:")
    for g in report.groups:
        print(f"  {g['group']:20} n={g['good_n']:<6} FRR={g['frr']:.1%}{'  <-- review' if g['flagged'] else ''}")
    for w in report.warnings:
        print("WARNING:", w)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    print(f"\nReport: {args.report}")
    if args.write:
        write_thresholds(report, s.QUALITY_THRESHOLDS_PATH)
        print(f"Thresholds written to {s.QUALITY_THRESHOLDS_PATH}; restart the service to use them.")
    else:
        print("Dry run. Add --write to save these thresholds.")
    return 0


def _cmd_init_secrets(args) -> int:
    from cryptography.fernet import Fernet

    from liveness_service.security.signing import ResultSigner

    s = get_settings()
    secrets_dir = s.PROJECT_ROOT / "secrets"
    secrets_dir.mkdir(exist_ok=True)
    key_path = secrets_dir / "result_signing_key.pem"
    if not key_path.exists():
        key_path.write_bytes(ResultSigner.generate_dev_key())
    env_path = s.PROJECT_ROOT / ".env"
    if env_path.exists() and not args.force:
        print(f"{env_path} exists; signing key at {key_path}. Use --force to rewrite .env.")
        return 0
    api_key = secrets.token_urlsafe(32)
    values = {
        "SERVICE_API_KEYS": api_key,
        "CMS_API_KEYS": secrets.token_urlsafe(32),
        "RESULT_SIGNING_KEY_PATH": key_path.as_posix(),
        "CAPTURE_ENCRYPTION_KEY": Fernet.generate_key().decode(),
        "ENABLE_DEMO_ENDPOINTS": "true",
    }
    example = s.PROJECT_ROOT / ".env.example"
    lines = example.read_text().splitlines() if example.exists() else ["ENVIRONMENT=development"]
    out, seen = [], set()
    for line in lines:
        name = line.split("=", 1)[0]
        if line.startswith("# Copy this file"):
            line = "# Local development settings. Do not commit."
        elif "=" in line and not line.startswith("#") and name in values:
            line, _ = f"{name}={values[name]}", seen.add(name)
        out.append(line)
    out += [f"{k}={v}" for k, v in values.items() if k not in seen]
    env_path.write_text("\n".join(out) + "\n")
    print(f"Wrote {env_path} and {key_path}.\nService API key for X-Service-Key: {api_key}")
    return 0


def _cmd_captures(args) -> int:
    from liveness_service.storage.capture_store import build_capture_store

    s = get_settings()
    store = build_capture_store(s)
    if args.action == "rotate-key":
        print(f"Re-encrypted {store.rotate_keys()} captures with the first CAPTURE_ENCRYPTION_KEY.")
    else:
        print(f"Deleted {store.purge(s.CAPTURE_RETENTION_DAYS * 86400)} captures older than "
              f"{s.CAPTURE_RETENTION_DAYS} days.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="liveness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("serve", help="run the API")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8000)
    sp.add_argument("--reload", action="store_true")
    sp.set_defaults(func=_cmd_serve)

    sp = sub.add_parser("models", help="list, fetch, verify or pin registry models")
    sp.add_argument("action", choices=["list", "fetch", "verify", "pin"])
    sp.add_argument("--only", nargs="*")
    sp.set_defaults(func=_cmd_models)

    sp = sub.add_parser("evaluate", help="offline evaluation")
    ev = sp.add_subparsers(dest="task", required=True)
    fm = ev.add_parser("face-match")
    fm.add_argument("--pairs", type=Path, required=True)
    fm.add_argument("--candidate-threshold", type=_candidate_threshold, action="append",
                    help="Evaluate an acceptance threshold; repeat for multiple candidates (default: 0.40)")
    fm.add_argument("--data-root", type=Path, required=True)
    fm.add_argument("--mlflow", action="store_true")
    pad = ev.add_parser("pad")
    pad.add_argument("--samples", type=Path, required=True)
    pad.add_argument("--data-root", type=Path, required=True)
    sp.set_defaults(func=_cmd_evaluate)

    sp = sub.add_parser("gates", help="check an evaluation report against the release gates")
    sp.add_argument("report", type=Path)
    sp.set_defaults(func=_cmd_gates)

    sp = sub.add_parser("drift", help="score drift from the prediction log")
    sp.add_argument("--task", choices=["face_match", "liveness"], default="face_match")
    sp.add_argument("--log", type=Path)
    sp.add_argument("--reference-days", type=float, default=28)
    sp.add_argument("--current-days", type=float, default=7)
    sp.add_argument("--model-version")
    sp.set_defaults(func=_cmd_drift)

    sp = sub.add_parser("calibrate", help="set quality-gate thresholds from labelled captures")
    cal = sp.add_subparsers(dest="target", required=True)
    q = cal.add_parser("quality")
    q.add_argument("--data", type=Path, required=True, help="folder with the capture images")
    q.add_argument("--labels", type=Path, required=True, help="CSV: file,label[,group]")
    q.add_argument("--target-frr", type=float, default=0.02, help="share of good frames the gate may reject")
    q.add_argument("--report", type=Path, default=Path("artifacts/reports/quality_calibration.json"))
    q.add_argument("--write", action="store_true", help="save to configs/quality_thresholds.yaml")
    sp.set_defaults(func=_cmd_calibrate)

    sp = sub.add_parser("captures", help="stored captures: re-encrypt with the new key, or purge past retention")
    sp.add_argument("action", choices=["rotate-key", "purge"])
    sp.set_defaults(func=_cmd_captures)

    sp = sub.add_parser("init-secrets", help="create local .env, signing key, encryption key and API key")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=_cmd_init_secrets)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(get_settings().LOG_LEVEL)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
