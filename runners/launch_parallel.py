#!/usr/bin/env python3
"""
launch_parallel.py — Launch N parallel scrapper workers, then merge + dedup.

Splits 500 trajectories across N workers, runs them in parallel, merges the
results, and deduplicates identical screenshots within the same viewport size.

Usage:
    python launch_parallel.py                          # 20 workers, all defaults
    python launch_parallel.py --workers 10             # 10 workers
    python launch_parallel.py --workers 20 --range 0-99  # first 100 trajs, 20 workers
"""
import argparse
import io
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

# Force UTF-8 output on Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent  # WebOSScrapper root
sys.path.insert(0, str(_ROOT / "src"))

from webos_scrapper.deduplication.image_dedup import ImageDeduplicator, ImageDedupConfig


def split_ranges(start: int, end: int, n_workers: int) -> list:
    """Split [start, end] into n_workers sub-ranges."""
    total = end - start + 1
    chunk = total // n_workers
    remainder = total % n_workers
    ranges = []
    current = start
    for i in range(n_workers):
        size = chunk + (1 if i < remainder else 0)
        if size <= 0:
            break
        ranges.append((current, current + size - 1))
        current += size
    return ranges


def dedup_screenshots(output_dir: Path):
    """Deduplicate steps within the same viewport using perceptual image hashing.

    Uses the project's ImageDeduplicator (pHash element-crop + full-screen).
    Groups trajectories by viewport size, runs dedup within each group,
    and saves the cleaned trajectories back.
    """
    print()
    print("  Deduplicating steps by viewport (perceptual hash)...")

    traj_dir = output_dir / "trajectories"
    screenshots_dir = output_dir / "screenshots"
    if not traj_dir.exists():
        print("  No trajectories directory found, skipping dedup.")
        return

    # Load all trajectories and group by viewport
    viewport_groups = defaultdict(list)
    for traj_file in sorted(traj_dir.glob("*.json")):
        try:
            with open(traj_file) as f:
                data = json.load(f)
            vp = data.get("viewport", {})
            vp_key = f"{vp.get('width', 0)}x{vp.get('height', 0)}"
            viewport_groups[vp_key].append(data)
        except Exception:
            continue

    total_before = 0
    total_after = 0

    dedup_config = ImageDedupConfig(
        element_hash_threshold=10,
        screen_hash_threshold=20,
        require_same_action_role=True,
        per_trajectory=False,  # deduplicate ACROSS trajectories within same viewport
    )

    for vp_key, trajs in viewport_groups.items():
        steps_before = sum(len(t.get("steps", [])) for t in trajs)
        total_before += steps_before

        # Run the ImageDeduplicator on this viewport group
        deduplicator = ImageDeduplicator(dedup_config, str(screenshots_dir))
        _, stats = deduplicator.deduplicate(trajs)

        steps_after = stats.get("kept", 0)
        total_after += steps_after
        removed = steps_before - steps_after

        if removed > 0:
            print(f"    {vp_key}: {steps_before} -> {steps_after} steps ({removed} duplicates removed)")

        # Save updated trajectories back
        for traj in trajs:
            traj["num_steps"] = len(traj.get("steps", []))
            traj_file = traj_dir / f"{traj['trajectory_id']}.json"
            with open(traj_file, "w") as f:
                json.dump(traj, f, indent=2)

    # Update merged raw file
    raw_dir = output_dir / "raw_trajectories"
    all_trajs = []
    for traj_file in sorted(traj_dir.glob("*.json")):
        with open(traj_file) as f:
            all_trajs.append(json.load(f))
    with open(raw_dir / "all_trajectories.json", "w") as f:
        json.dump(all_trajs, f, indent=2)

    removed_total = total_before - total_after
    print(f"  Dedup complete: {total_before} -> {total_after} steps ({removed_total} duplicates removed)")


def merge_worker_results(output_dir: Path):
    """Merge all worker JSON files into all_trajectories.json."""
    raw_dir = output_dir / "raw_trajectories"
    worker_files = sorted(raw_dir.glob("worker_*.json"))

    if not worker_files:
        print("  No worker files to merge.")
        return

    all_results = []
    for wf in worker_files:
        try:
            with open(wf) as f:
                data = json.load(f)
            all_results.extend(data)
        except Exception as e:
            print(f"  Warning: failed to read {wf.name}: {e}")

    # Sort by trajectory ID for deterministic output
    all_results.sort(key=lambda t: t.get("trajectory_id", ""))

    with open(raw_dir / "all_trajectories.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"  Merged {len(all_results)} trajectories from {len(worker_files)} workers")

    # Merge summaries
    total_summary = {
        "trajectories_total": 0,
        "trajectories_succeeded": 0,
        "total_steps": 0,
        "steps_captured": 0,
        "errors": 0,
    }
    for sf in sorted(output_dir.glob("scrapper_summary_worker_*.json")):
        try:
            with open(sf) as f:
                s = json.load(f)
            for k in total_summary:
                total_summary[k] += s.get(k, 0)
        except Exception:
            pass

    total_summary["output_dir"] = str(output_dir)
    with open(output_dir / "scrapper_summary.json", "w") as f:
        json.dump(total_summary, f, indent=2)

    # Viewport distribution
    vp_counts = defaultdict(int)
    for t in all_results:
        vp = t.get("viewport", {})
        vp_counts[f"{vp.get('width', '?')}x{vp.get('height', '?')}"] += 1

    print("\n  Viewport distribution:")
    for vp, count in sorted(vp_counts.items(), key=lambda x: -x[1]):
        print(f"    {vp}: {count} trajectories")


def main():
    parser = argparse.ArgumentParser(description="Launch parallel Win11 React scrappers")
    parser.add_argument("--workers", type=int, default=20, help="Number of parallel workers (default: 20)")
    parser.add_argument(
        "--trajectories",
        default=str(_ROOT / "trajectories" / "win11_css_500.jsonl"),
        help="Path to trajectories file",
    )
    parser.add_argument("--output", default="./outputs/win11_offline", help="Output directory")
    parser.add_argument("--url", default="http://localhost:3000/", help="Win11 React URL")
    parser.add_argument("--range", default=None, help="Overall trajectory range e.g. '0-499'")
    parser.add_argument("--headless", default="true", help="Run headless (default: true)")
    parser.add_argument("--explore-interval", type=int, default=3, help="DOM scan every N steps (0=off)")
    parser.add_argument("--timeout", type=int, default=10000, help="Action timeout in ms")
    parser.add_argument("--no-randomize-viewport", action="store_true", help="Disable viewport randomization")
    parser.add_argument("--skip-dedup", action="store_true", help="Skip screenshot deduplication")
    parser.add_argument("--resume", action="store_true", help="Resume from last run — skip already completed trajectories")
    parser.add_argument(
        "--config", default=None,
        help="YAML config file — when provided, run full pipeline (stages 2-6: "
             "dedup, annotate, reject, verify, task-gen, assembly) after scraping, "
             "just like run_from_config.py",
    )
    args = parser.parse_args()

    # Count total trajectories
    with open(args.trajectories) as f:
        total_lines = sum(1 for _ in f)

    if args.range:
        start, end = args.range.split("-")
        start, end = int(start), int(end)
    else:
        start, end = 0, total_lines - 1

    total = end - start + 1
    n_workers = min(args.workers, total)
    ranges = split_ranges(start, end, n_workers)

    print()
    print("  ╔══════════════════════════════════════════════════════════════╗")
    print("  ║  Win11 React — Parallel Trajectory Scrapper                 ║")
    print("  ╚══════════════════════════════════════════════════════════════╝")
    print()
    print(f"  Trajectories:  {total} ({start}-{end})")
    print(f"  Workers:       {n_workers}")
    print(f"  Chunk size:    ~{total // n_workers} trajectories per worker")
    print(f"  Output:        {args.output}")
    print(f"  Viewport:      {'randomized' if not args.no_randomize_viewport else 'fixed'}")
    print()

    # Ensure output dirs exist
    output = Path(args.output)
    (output / "screenshots").mkdir(parents=True, exist_ok=True)
    (output / "raw_trajectories").mkdir(parents=True, exist_ok=True)
    (output / "trajectories").mkdir(parents=True, exist_ok=True)

    # Launch workers
    script = str(_HERE / "run_win11_scrapper.py")
    processes = []
    launch_start = time.time()

    for i, (r_start, r_end) in enumerate(ranges):
        cmd = [
            sys.executable, script,
            "--trajectories", args.trajectories,
            "--output", args.output,
            "--url", args.url,
            "--range", f"{r_start}-{r_end}",
            "--headless", args.headless,
            "--explore-interval", str(args.explore_interval),
            "--timeout", str(args.timeout),
            "--worker-id", str(i),
        ]
        if args.no_randomize_viewport:
            cmd.append("--no-randomize-viewport")
        if args.resume:
            cmd.append("--resume")

        print(f"  Launching worker {i:2d}: range {r_start}-{r_end} ({r_end - r_start + 1} trajectories)")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        processes.append((i, r_start, r_end, proc))

    print(f"\n  All {n_workers} workers launched.\n")

    # ── Live dashboard — poll progress files, render in-place ──
    progress_dir = output / ".progress"
    progress_dir.mkdir(parents=True, exist_ok=True)
    finished_workers = set()
    worker_returns = {}
    rendered_once = False

    # Dashboard layout:
    #   1  ╭─── Overall ───────────────────────────────────────────────╮
    #   2  │  ████████░░░░  120/500  24.0%  │  1840 steps  12 err     │
    #   3  │  Elapsed: 5m32s   ETA: ~18m    │  8/10 workers done      │
    #   4  ╰───────────────────────────────────────────────────────────╯
    #   5  (blank)
    #   6..N+5  worker lines
    #   N+6  (blank)
    # Total = N + 6 lines
    dashboard_height = n_workers + 6

    while True:
        # Check which processes are done
        for i, r_start, r_end, proc in processes:
            if i not in finished_workers:
                ret = proc.poll()
                if ret is not None:
                    finished_workers.add(i)
                    worker_returns[i] = ret

        # Read progress files
        total_done = 0
        total_total = 0
        total_errors = 0
        total_steps = 0
        worker_lines = []
        for i, r_start, r_end, proc in processes:
            pfile = progress_dir / f"worker_{i}.json"
            wtotal = r_end - r_start + 1
            try:
                with open(pfile) as f:
                    p = json.load(f)
                done = p.get("done", 0)
                wtotal = p.get("total", wtotal)
                errs = p.get("errors", 0)
                cur = p.get("current_traj", "?")
                steps_w = p.get("steps_captured", 0)
                elapsed_w = p.get("elapsed", 0)

                total_done += done
                total_total += wtotal
                total_errors += errs
                total_steps += steps_w

                pct = done / wtotal if wtotal > 0 else 0
                bar_len = 25
                filled = int(pct * bar_len)
                bar = "━" * filled + "╌" * (bar_len - filled)

                if i in finished_workers:
                    ret = worker_returns.get(i, "?")
                    if ret == 0:
                        worker_lines.append(f"  W{i:02d} [{bar}] {done:3d}/{wtotal:3d}  OK  {steps_w} steps")
                    else:
                        worker_lines.append(f"  W{i:02d} [{bar}] {done:3d}/{wtotal:3d}  FAIL(exit {ret})")
                else:
                    rate = f"{done/elapsed_w:.2f}/s" if elapsed_w > 10 else "  ..."
                    err_tag = f" {errs}err" if errs > 0 else ""
                    worker_lines.append(
                        f"  W{i:02d} [{bar}] {done:3d}/{wtotal:3d}  "
                        f"{rate:>7s}{err_tag}  {cur}"
                    )
            except (FileNotFoundError, json.JSONDecodeError, ValueError):
                total_total += wtotal
                if i in finished_workers:
                    ret = worker_returns.get(i, "?")
                    worker_lines.append(f"  W{i:02d} [{'━' * 25}] DONE (exit {ret})")
                else:
                    worker_lines.append(f"  W{i:02d} [{'╌' * 25}]   0/{wtotal:3d}  starting...")

        # Compute stats
        elapsed = time.time() - launch_start
        mins = int(elapsed // 60)
        secs_e = elapsed % 60
        overall_pct = total_done / total_total * 100 if total_total > 0 else 0

        # ETA
        if total_done > 0:
            rate_traj = total_done / elapsed
            remaining = total_total - total_done
            eta_secs = remaining / rate_traj
            eta_mins = int(eta_secs // 60)
            eta_s = int(eta_secs % 60)
            eta_str = f"~{eta_mins}m{eta_s:02d}s"
        else:
            eta_str = "calculating..."

        # Overall progress bar
        obar_len = 30
        ofilled = int(overall_pct / 100 * obar_len)
        obar = "█" * ofilled + "░" * (obar_len - ofilled)

        # Move cursor up to overwrite previous dashboard
        if rendered_once:
            sys.stdout.write(f"\033[{dashboard_height}A\033[J")

        W = 64  # box inner width
        sys.stdout.write(f"  ╭{'─' * W}╮\n")
        line1 = f"  {obar}  {total_done}/{total_total}  {overall_pct:5.1f}%  |  {total_steps} steps  {total_errors} err"
        sys.stdout.write(f"  │{line1:<{W}}│\n")
        line2 = f"  Elapsed: {mins}m{secs_e:04.1f}s   ETA: {eta_str}  |  {len(finished_workers)}/{n_workers} workers done"
        sys.stdout.write(f"  │{line2:<{W}}│\n")
        sys.stdout.write(f"  ╰{'─' * W}╯\n")
        sys.stdout.write("\n")
        for wl in worker_lines:
            sys.stdout.write(f"{wl:<80s}\n")
        sys.stdout.write("\n")
        sys.stdout.flush()
        rendered_once = True

        if len(finished_workers) >= len(processes):
            break

        time.sleep(2)

    # Final worker status
    print()
    for i, r_start, r_end, proc in processes:
        ret = worker_returns.get(i, proc.wait())
        status = "OK" if ret == 0 else f"FAILED (exit {ret})"
        print(f"  Worker {i:2d} ({r_start}-{r_end}): {status}")

    elapsed = time.time() - launch_start
    minutes = int(elapsed // 60)
    secs = elapsed % 60
    print(f"\n  All workers finished in {minutes}m {secs:.0f}s")

    # Cleanup progress files
    for pf in progress_dir.glob("*.json"):
        pf.unlink(missing_ok=True)
    try:
        progress_dir.rmdir()
    except OSError:
        pass

    # Merge results
    print("\n  Merging worker results...")
    merge_worker_results(output)

    # Dedup screenshots
    if not args.skip_dedup:
        dedup_screenshots(output)

    # Final summary
    print()
    print("  ╔══════════════════════════════════════════════════════════════╗")
    print("  ║  PARALLEL SCRAPPING COMPLETE                                ║")
    print("  ╚══════════════════════════════════════════════════════════════╝")
    print()

    try:
        with open(output / "scrapper_summary.json") as f:
            summary = json.load(f)
        print(f"  Trajectories:      {summary['trajectories_succeeded']}/{summary['trajectories_total']} succeeded")
        print(f"  Total steps:       {summary['total_steps']}")
        print(f"  Steps captured:    {summary['steps_captured']}")
        print(f"  Errors:            {summary['errors']}")
    except Exception:
        pass

    print(f"  Output:            {output}")
    print()

    # ── Run full pipeline (stages 2-6) if --config was provided ──────────
    if args.config:
        _run_pipeline_stages(args.config, output)


def _run_pipeline_stages(config_path: str, output_dir: Path):
    """Run pipeline stages 2-6 on the scraped data, mirroring run_from_config.py.

    Loads the YAML config, overrides output_dir to point at the scrapper output,
    then runs: dedup → annotate → reject → verify → task-gen → assembly.
    """
    from webos_scrapper.core.config import PipelineConfig

    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = _HERE / config_file
    if not config_file.exists():
        print(f"  Config file not found: {config_file}")
        return

    print()
    print("  ╔══════════════════════════════════════════════════════════════╗")
    print("  ║  PIPELINE STAGES 2-6 (from config)                         ║")
    print("  ╚══════════════════════════════════════════════════════════════╝")
    print()
    print(f"  Config:  {config_file.name}")
    print(f"  Output:  {output_dir}")
    print()

    config = PipelineConfig.from_yaml(str(config_file))
    # Override output_dir so the pipeline writes into the scrapper output
    config.output_dir = str(output_dir)

    has_llm = bool(config.api_key)
    if not has_llm:
        print("  Warning: No API key found — LLM stages (annotate/reject/verify) will be skipped")
        print("           Set OPENAI_API_KEY in your environment or .env file")

    pipeline_start = time.time()
    stage_times = {}

    # ── Load raw trajectories ────────────────────────────────────────────
    raw_path = output_dir / "raw_trajectories" / "all_trajectories.json"
    if not raw_path.exists():
        # Try loading individual trajectory files
        traj_dir = output_dir / "trajectories"
        if traj_dir.exists():
            trajectories = []
            for p in sorted(traj_dir.glob("*.json")):
                with open(p) as f:
                    trajectories.append(json.load(f))
            # Save merged for future use
            raw_dir = output_dir / "raw_trajectories"
            raw_dir.mkdir(exist_ok=True)
            with open(raw_dir / "all_trajectories.json", "w") as f:
                json.dump(trajectories, f, indent=2)
        else:
            print(f"  No trajectory data found in {output_dir}")
            return
    else:
        with open(raw_path) as f:
            trajectories = json.load(f)

    total_steps_raw = sum(len(t.get("steps", [])) for t in trajectories)
    print(f"  Loaded {len(trajectories)} trajectories ({total_steps_raw} total steps)")

    if not trajectories:
        print("  No trajectories loaded — aborting pipeline stages")
        return

    # Preserve exploration data before dedup removes steps
    all_explorations = []
    for traj in trajectories:
        traj_url = traj.get("url", "")
        traj_id = traj.get("trajectory_id", "")
        for step in traj.get("steps", []):
            exploration = step.get("exploration")
            if exploration:
                all_explorations.append({
                    "exploration": exploration,
                    "step": step,
                    "traj_url": traj_url,
                    "traj_id": traj_id,
                })
    preserved_explorations = all_explorations

    # Import pipeline stage functions
    from webos_scrapper.pipeline import (
        _annotate_parallel,
        _reject_parallel,
        _verify_parallel,
        _assemble_dataset,
    )
    from webos_scrapper.deduplication.image_dedup import deduplicate_trajectories

    def _fmt(seconds):
        if seconds < 60:
            return f"{seconds:.1f}s"
        m = int(seconds // 60)
        s = seconds % 60
        return f"{m}m {s:.0f}s"

    # ── STAGE 2: Image-based Deduplication ───────────────────────────────
    print()
    print(f"  {'─' * 64}")
    print(f"  STAGE 2: Image-based Step Deduplication")
    print(f"  {'─' * 64}")
    t0 = time.time()

    screenshots_dir = str(output_dir / "screenshots")
    trajectories, dedup_stats = deduplicate_trajectories(
        trajectories,
        screenshots_dir=screenshots_dir,
        element_hash_threshold=10,
        screen_hash_threshold=20,
        require_same_action_role=True,
        per_trajectory=True,
    )

    removed = dedup_stats["total_before"] - dedup_stats["kept"]
    stage_times["Dedup"] = time.time() - t0
    total_steps = sum(len(t.get("steps", [])) for t in trajectories)
    print(f"  {dedup_stats['total_before']} steps -> {dedup_stats['kept']} unique "
          f"(removed {removed}) ({_fmt(stage_times['Dedup'])})")

    # Save deduped snapshot
    dedup_dir = output_dir / "deduped"
    dedup_dir.mkdir(exist_ok=True)
    with open(dedup_dir / "after_dedup.json", "w") as f:
        json.dump(trajectories, f, indent=2)

    # ── STAGE 3: LLM Annotation ─────────────────────────────────────────
    annotated_count = 0
    exploration_annotated = 0

    if has_llm and not config.skip_annotation:
        print()
        print(f"  {'─' * 64}")
        print(f"  STAGE 3: LLM Annotation ({config.parallel.max_llm_workers} workers)")
        print(f"  {'─' * 64}")
        t0 = time.time()

        trajectories, annotated_count, exploration_annotated, unique_elems = _annotate_parallel(
            config, trajectories, output_dir,
            preserved_explorations=preserved_explorations,
        )

        stage_times["Annotation"] = time.time() - t0
        print(f"  {annotated_count}/{total_steps} steps annotated ({_fmt(stage_times['Annotation'])})")
    else:
        print("\n  Skipping annotation (no API key or skip_annotation=true)")

    # ── STAGE 4: Rejection Filter ────────────────────────────────────────
    rejection_kept = total_steps
    rejection_rejected = 0

    if has_llm and not config.skip_rejection:
        print()
        print(f"  {'─' * 64}")
        print(f"  STAGE 4: Rejection Filter")
        print(f"  {'─' * 64}")
        t0 = time.time()

        trajectories, rejection_kept, rejection_rejected = _reject_parallel(
            config, trajectories, output_dir
        )

        stage_times["Rejection"] = time.time() - t0
        print(f"  Kept {rejection_kept}, rejected {rejection_rejected} ({_fmt(stage_times['Rejection'])})")
    else:
        print("\n  Skipping rejection")

    # ── STAGE 5: Dual-LLM Verification ──────────────────────────────────
    verify_passed = 0
    verify_failed = 0

    if has_llm and not config.skip_verification:
        print()
        print(f"  {'─' * 64}")
        print(f"  STAGE 5: Dual-LLM Verification")
        print(f"  {'─' * 64}")
        t0 = time.time()

        trajectories, verify_passed, verify_failed = _verify_parallel(
            config, trajectories, output_dir
        )

        stage_times["Verification"] = time.time() - t0
        print(f"  Verified {verify_passed}, failed {verify_failed} ({_fmt(stage_times['Verification'])})")
    else:
        print("\n  Skipping verification")
        if has_llm and config.skip_verification:
            for traj in trajectories:
                for step in traj.get("steps", []):
                    if step.get("annotation") and not step.get("rejected", False):
                        step["verified"] = True

    # ── STAGE 6: Task Generation ─────────────────────────────────────────
    task_stats = None

    if not config.skip_task_generation:
        print()
        print(f"  {'─' * 64}")
        print(f"  STAGE 6: Training Task Generation")
        print(f"  {'─' * 64}")
        t0 = time.time()

        from webos_scrapper.annotation.task_gen import TaskGenerator
        generator = TaskGenerator(config.task_generator)

        tasks_dir = output_dir / "training_tasks"
        task_stats, all_tasks = generator.generate_tasks(
            trajectories,
            config.crawler.viewport_width,
            config.crawler.viewport_height,
            str(tasks_dir),
            preserved_explorations=preserved_explorations,
        )

        stage_times["Task Gen"] = time.time() - t0
        total_tasks = sum(
            task_stats.get(k, 0)
            for k in ("grounding_tasks", "grounding_bbox_tasks", "captioning_tasks",
                       "exploration_grounding_tasks", "exploration_grounding_bbox_tasks",
                       "exploration_captioning_tasks", "element_identification_tasks")
        )
        print(f"  Generated {total_tasks} tasks ({_fmt(stage_times['Task Gen'])})")
    else:
        print("\n  Skipping task generation")

    # ── STAGE 7: Dataset Assembly ────────────────────────────────────────
    print()
    print(f"  {'─' * 64}")
    print(f"  STAGE 7: Dataset Assembly")
    print(f"  {'─' * 64}")
    t0 = time.time()

    dataset = _assemble_dataset(trajectories, config)
    dataset_path = output_dir / "final_dataset"
    dataset_path.mkdir(exist_ok=True)
    with open(dataset_path / "dataset.json", "w") as f:
        json.dump(dataset, f, indent=2)

    stage_times["Assembly"] = time.time() - t0
    print(f"  Saved -> {dataset_path / 'dataset.json'} ({_fmt(stage_times['Assembly'])})")

    # ── Final summary ────────────────────────────────────────────────────
    elapsed = time.time() - pipeline_start
    print()
    print("  ╔══════════════════════════════════════════════════════════════╗")
    print("  ║  FULL PIPELINE COMPLETE                                     ║")
    print("  ╚══════════════════════════════════════════════════════════════╝")
    print()
    print(f"  Total time:        {_fmt(elapsed)}")
    print(f"  Trajectories:      {len(trajectories)}")
    print(f"  Raw steps:         {total_steps_raw}")
    print(f"  After dedup:       {dedup_stats['kept']}")
    if has_llm and not config.skip_annotation:
        print(f"  Annotated:         {annotated_count}")
    if has_llm and not config.skip_rejection:
        print(f"  After rejection:   {rejection_kept}")
    if has_llm and not config.skip_verification:
        print(f"  Verified:          {verify_passed}")
    if task_stats:
        print(f"  Training tasks:    {total_tasks}")
    print(f"  Output:            {output_dir}")
    print()

    # Save summary JSON
    summary = {
        "mode": "launch_parallel_full_pipeline",
        "elapsed_seconds": elapsed,
        "config": str(config_file),
        "trajectories": len(trajectories),
        "raw_steps": total_steps_raw,
        "after_dedup": dedup_stats["kept"],
        "annotated": annotated_count,
        "rejected": rejection_rejected,
        "kept_after_rejection": rejection_kept,
        "verified": verify_passed,
        "stage_times": {k: round(v, 2) for k, v in stage_times.items()},
    }
    if task_stats:
        summary["task_stats"] = task_stats
    with open(output_dir / "pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
