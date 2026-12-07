"""Run offline Docker ablations and write scores, candidate recall, and run audits."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repro_20261201"))
from score_pred import iou_for_equal_boxes


PROFILES = {"C0": "r10-base", "A1": "r10-dino", "B1": "r10-loftr", "C1": "r10-both"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def logged_run(command, path):
    started = time.monotonic()
    with path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
    return process.returncode, round(time.monotonic() - started, 2)


def mount(source, destination, readonly=False):
    return ["--mount", f"type=bind,source={source.resolve()},target={destination}"
            + (",readonly" if readonly else "")]


def breakdown(input_dir, archive, cases, prediction, trace):
    with ZipFile(archive) as source:
        label, = [path for path in source.namelist() if path.endswith("/val/patch_gt.json")]
        truth = json.loads(source.read(label))
    file_ids = {row["file_name"]: row["image_id"] for row in load(input_dir / "info.json")}
    queries = load(input_dir / "queries.json")
    answers = {q["query_id"]: truth[PurePosixPath(q["image_patch"].replace("\\", "/")).name]
               for q in queries}
    predictions = {(p["query_id"], p["type"]): p for p in prediction}
    base = {row["query_id"]: row for row in trace.get("baseline_candidates", ())}
    hard = [qid for qid in answers if len(base.get(qid, {}).get("exact", ())) != 1]
    cohorts = {"all": list(answers), "no_unique_anchor": hard}
    for qid in answers:
        tags = cases.get(str(qid), [])
        for tag in ([tags] if isinstance(tags, str) else tags):
            cohorts.setdefault(f"case/{tag}", []).append(qid)
    candidates = {
        label: {row["query_id"]: row["image_ids"] for row in trace[key]}
        for label, key in (("baseline", "baseline_candidates"), ("dino", "dino_candidates"),
                           ("planned", "model_candidates"))
        if key in trace
    }
    result = {}
    for name, qids in cohorts.items():
        counts = dict.fromkeys(("r1", "r5", "source_correct", "acc50", "acc75", "raw50", "raw75"), 0)
        recall = {}
        for qid in qids:
            row = answers[qid]
            true_id = file_ids[row["image"]]
            ranking = predictions[qid, "retrieval"]["ranking"]
            grounding = predictions[qid, "grounding"]
            counts["r1"] += ranking[0] == true_id
            counts["r5"] += true_id in ranking[:5]
            if true_id == grounding["image_id"]:
                counts["source_correct"] += 1
                expanded = iou_for_equal_boxes(grounding["bbox"], row["bbox"], 384)
                raw = iou_for_equal_boxes(grounding["bbox"], row["bbox"], 128)
                for key, hit in (("acc50", expanded >= 0.5), ("acc75", expanded >= 0.75),
                                 ("raw50", raw >= 0.5), ("raw75", raw >= 0.75)):
                    counts[key] += hit
        for label, rows in candidates.items():
            covered = [qid for qid in qids if qid in rows]
            recall[label] = {"queries_with_candidates": sum(bool(rows[qid]) for qid in covered),
                             "hits": {
                                 str(k): sum(file_ids[answers[qid]["image"]] in rows[qid][:k]
                                             for qid in qids if qid in rows)
                                 for k in (8, 16, 32)
                             }}
        result[name] = {"queries": len(qids), "hits": counts, "candidate_hits": recall}
    return result


def health_errors(profile, trace, seconds, max_seconds):
    audit = trace.get("run_audit", {})
    issues = []
    if not audit or not audit.get("queries") or audit.get("decoded_gallery") != audit.get("gallery"):
        issues.append("input scan incomplete")
    if any(audit.get(key, 0) for key in ("unreadable_gallery", "unreadable_queries",
                                      "dimension_mismatches", "resized_queries")):
        issues.append("input decode or dimension audit failed")
    if trace.get("fatal_fallback") or trace.get("model_error"):
        issues.append("fallback or model error")
    if profile in ("A1", "B1", "C1"):
        status = trace.get("model_status")
        if trace.get("model_profile") != PROFILES[profile]:
            issues.append(f"unexpected model profile: {trace.get('model_profile')}")
        if status not in ("completed", "no_active_queries"):
            issues.append(f"model status: {status}")
        if status == "completed" and trace.get("model_device") != "cuda":
            issues.append("GPU path not exercised")
        if status == "completed" and profile in ("B1", "C1") and not trace.get("geometry_pairs"):
            issues.append("geometry was not exercised")
    if seconds > max_seconds:
        issues.append(f"wall time exceeded {max_seconds} s")
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "zip", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--image", default="qiyuan-drone:r10-candidate")
    parser.add_argument("--profiles", nargs="+", choices=(*PROFILES, "R9"),
                        default=list(PROFILES))
    parser.add_argument("--release-profile", choices=("A1", "B1", "C1"),
                        help="Run image CMD without overrides and check this default profile")
    parser.add_argument("--r9-image", help="Exact archived r9 image tag or digest, if available")
    parser.add_argument("--cases", type=Path, help="JSON mapping query_id to stress case")
    parser.add_argument("--max-seconds", type=float, default=3000)
    args = parser.parse_args()
    if "R9" in args.profiles and not args.r9_image:
        parser.error("--r9-image is required with the R9 profile")
    cases = load(args.cases) if args.cases else {}
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("--out must be empty for a fresh comparison")
    results = {}
    for profile in ([args.release_profile] if args.release_profile else args.profiles):
        out = args.out / profile
        out.mkdir()
        command = ["docker", "run", "--rm", "--network", "none", "--shm-size", "512m",
                   *mount(args.input, "/input_path", readonly=True), *mount(out, "/output_path")]
        if args.release_profile:
            command += ["--gpus", "all", "-e", "QIYUAN_DIAGNOSTICS=/output_path/trace.json",
                        args.image]
        elif profile == "R9":
            command += [args.r9_image, "python", "/workspace/run.py", "--budget-seconds",
                        "3300", "--lightglue-candidates", "8", "--diagnostics",
                        "/output_path/trace.json"]
        else:
            command += ["--gpus", "all", args.image, "python", "/workspace/run.py",
                        "--model-profile", PROFILES[profile], "--diagnostics", "/output_path/trace.json"]
        print(f"\n=== {profile} ===", flush=True)
        code, seconds = logged_run(command, out / "run.log")
        score = out / "score.json"
        pred = out / "pred.json"
        trace_path = out / "trace.json"
        if code or not pred.is_file() or not trace_path.is_file():
            results[profile] = {"seconds": seconds, "issues": [f"incomplete Docker run ({code})"]}
            continue
        trace = load(trace_path)
        issues = health_errors(profile, trace, seconds, args.max_seconds)
        if args.release_profile and trace.get("model_status") != "completed":
            issues.append("release did not exercise the full model path")
        if args.release_profile and trace.get("queries_without_model_candidates"):
            issues.append("at least one active query had no model candidates")
        smoke = [sys.executable, str(ROOT / "tools" / "smoke_check.py"), "--input",
                 str(args.input), "--pred", str(pred)]
        if logged_run(smoke, out / "smoke.log")[0]:
            results[profile] = {"seconds": seconds, "issues": [*issues, "invalid pred.json"]}
            continue
        scorer = [sys.executable, str(ROOT / "repro_20261201" / "score_pred.py"),
                  "--input-dir", str(args.input), "--zip", str(args.zip),
                  "--pred", str(pred), "--out", str(score)]
        if logged_run(scorer, out / "score.log")[0]:
            results[profile] = {"seconds": seconds, "issues": [*issues, "scoring failed"]}
            continue
        result = load(score)
        write(out / "breakdown.json", breakdown(args.input, args.zip, cases, load(pred), trace))
        results[profile] = {"seconds": seconds, "score": result["expanded_score_estimate"],
                            "hits": result["hits"], "queries": result["queries"],
                            "run_audit": trace.get("run_audit", {}), "issues": issues}
    write(args.out / "summary.json", results)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    raise SystemExit(int(any(row["issues"] for row in results.values())))


if __name__ == "__main__":
    main()
