#!/usr/bin/env python3
"""
WebOSScrapper Pipeline Orchestrator (v2)

Full 6-stage pipeline with parallel execution and progress bars:
1. Parallel Trajectory Crawling — N browser agents with live progress
2. Parallel LLM Annotation — M concurrent API calls with progress
3. Parallel Rejection Filter — Rule-based + LLM scoring with progress
4. Parallel Verification — Dual-LLM verification with progress
5. Task Generation — Grounding + captioning training tasks
6. Dataset Assembly — Compile into structured JSON

Usage:
    python main.py                   # uses config.yml
    python main.py --quick           # 2 trajectories, skip LLM stages
    python -m webos_scrapper.run_pipeline --help  # CLI mode
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from webos_scrapper.core.config import (
    AnnotatorConfig,
    ExplorationAnnotatorConfig,
    CrawlerConfig,
    PipelineConfig,
    TrajectoryConfig,
)
from webos_scrapper.crawler.browser import OSCrawler
from webos_scrapper.exploration.explorer import ElementExplorer
from webos_scrapper.annotation.annotator import FunctionalityAnnotator
from webos_scrapper.trajectory.vlm_agent import LLMTrajectoryAgent
from webos_scrapper.trajectory.site_configs import get_site_config
from webos_scrapper.trajectory.runner import (
    TrajectoryRunner, VLMStrategy, CSSStrategy,
)

# For parallel printing
_print_lock = Lock()


def _safe_print(*args, **kwargs):
    with _print_lock:
        tqdm.write(" ".join(str(a) for a in args))


def _format_time(seconds: float) -> str:
    """Format seconds into a human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}m {secs:.0f}s"


def _stage_header(number: int, emoji: str, title: str):
    """Print a formatted stage header."""
    print()
    print(f"  {'─' * 64}")
    print(f"  {emoji}  STAGE {number}: {title}")
    print(f"  {'─' * 64}")


# ──────────────────────────────────────────────────────────────────────────────
# Stage 1: Parallel Crawling
# ──────────────────────────────────────────────────────────────────────────────

def _run_trajectory(config, strategy, output_dir, agent_id, pbar):
    """Execute a single trajectory using the unified TrajectoryRunner."""
    runner = TrajectoryRunner(config, strategy, output_dir, agent_id, pbar)
    return runner.run()


def _crawl_parallel(config, strategies, output_dir, desc="🌐 Crawling", colour="cyan"):
    """Execute trajectories in parallel using the unified runner."""
    max_agents = min(config.parallel.max_browser_agents, len(strategies))
    # Total timeout: enough for all trajectories to complete sequentially at worst
    # (num_trajectories / max_agents) batches * max_steps * 60s per step
    batches = max(1, len(strategies) // max_agents)
    max_timeout = batches * config.trajectory.max_steps_per_trajectory * 60

    with tqdm(
        total=len(strategies),
        desc=f"  {desc}",
        unit="traj",
        bar_format="  {l_bar}{bar:30}{r_bar}",
        colour=colour,
    ) as pbar:
        results = [None] * len(strategies)

        with ThreadPoolExecutor(max_workers=max_agents) as pool:
            future_to_idx = {
                pool.submit(
                    _run_trajectory,
                    config, strategy, output_dir, i % max_agents, pbar,
                ): i
                for i, strategy in enumerate(strategies)
            }

            try:
                for future in as_completed(future_to_idx, timeout=max_timeout):
                    idx = future_to_idx[future]
                    try:
                        results[idx] = future.result(timeout=60)
                    except Exception as e:
                        _safe_print(f"    ✗ Trajectory {idx} error: {e}")
                        pbar.update(1)
            except TimeoutError:
                remaining = sum(1 for r in results if r is None)
                _safe_print(f"    ⚠ Global timeout reached, {remaining} agents still running — continuing with completed results")
                for future in future_to_idx:
                    future.cancel()

    return [r for r in results if r is not None]


# ──────────────────────────────────────────────────────────────────────────────
# Stage 2: Parallel LLM Annotation
# ──────────────────────────────────────────────────────────────────────────────

def _annotate_parallel(config, trajectories, output_dir, preserved_explorations=None):
    """Annotate all trajectory steps AND exploration elements in parallel.

    Stage 2a: Annotate each unique step with the step annotator model.
    Stage 2b: Collect all exploration elements across steps + preserved_explorations,
              deduplicate them (same role+name appears only once), then annotate
              each unique element with the exploration annotator model.
    """
    client = config.get_openai_client()
    annotator = FunctionalityAnnotator(config.annotator, client)
    # Exploration annotator — may use a different (cheaper) model
    exploration_annotator = FunctionalityAnnotator(config.exploration_annotator, client)
    max_workers = config.parallel.max_llm_workers

    # ── 2a: Annotate trajectory steps (batched, parallel) ────────────────
    # Steps are batched PER TRAJECTORY so the LLM sees coherent context.
    # Each batch is one future → up to max_llm_workers futures run at once.
    # batch_size=1 falls back to one-step-at-a-time (old behaviour).
    batch_size = getattr(config.annotator, "batch_size", 1)

    step_batches: list[list[tuple]] = []  # list of [(t_idx, s_idx, step), ...]
    for t_idx, traj in enumerate(trajectories):
        traj_steps = [
            (t_idx, s_idx, step)
            for s_idx, step in enumerate(traj.get("steps", []))
        ]
        for i in range(0, len(traj_steps), batch_size):
            step_batches.append(traj_steps[i:i + batch_size])

    total_steps_to_annotate = sum(len(b) for b in step_batches)
    annotated_count = 0

    with tqdm(
        total=total_steps_to_annotate,
        desc="  🏷️  Annotating steps",
        unit="step",
        bar_format="  {l_bar}{bar:30}{r_bar}",
        colour="green",
    ) as pbar:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            # Submit one future per batch
            future_to_batch = {
                pool.submit(
                    annotator.annotate_steps_batch,
                    [s for _, _, s in batch]
                ): batch
                for batch in step_batches
            }

            for future in as_completed(future_to_batch):
                batch = future_to_batch[future]
                try:
                    annotated_steps = future.result()
                    for (t_idx, s_idx, _), annotated_step in zip(batch, annotated_steps):
                        trajectories[t_idx]["steps"][s_idx] = annotated_step
                        if annotated_step.get("annotation"):
                            annotated_count += 1
                except Exception as e:
                    _safe_print(f"    ⚠ Batch annotation error: {e}")
                pbar.update(len(batch))
                pbar.set_postfix_str(f"✓ {annotated_count} annotated")

    # ── 2b: Collect + deduplicate exploration elements ────────────────────
    # Gather all explorations, build a global deduplicated annotation batch.
    # After annotating, write back to ALL explorations (not just the one that
    # contributed unique elements) using a global (role, name) → annotation dict.
    exploration_pairs = []
    seen_element_keys: set = set()  # (role, name) pairs already queued for annotation
    all_explorations_for_writeback: list = []  # ALL explorations (for global write-back)

    def _collect_exploration(exploration, axtree):
        """Deduplicate elements and queue unseen ones for annotation.
        Keeps track of ALL explorations for the global write-back pass."""
        all_explorations_for_writeback.append(exploration)
        elements = exploration.get("explored_elements", [])
        unique_elements = []
        for elem in elements:
            key = (elem.get("role", "").lower(), (elem.get("name") or "").lower()[:60])
            if key not in seen_element_keys:
                seen_element_keys.add(key)
                unique_elements.append(elem)
        if unique_elements:
            deduped_exploration = dict(exploration)
            deduped_exploration["explored_elements"] = unique_elements
            exploration_pairs.append((deduped_exploration, axtree))

    for traj in trajectories:
        for step in traj.get("steps", []):
            if step.get("exploration"):
                _collect_exploration(step["exploration"], step.get("post_axtree", ""))

    if preserved_explorations:
        for exp_data in preserved_explorations:
            exploration = exp_data.get("exploration")
            axtree = exp_data.get("step", {}).get("post_axtree", "")
            if exploration:
                _collect_exploration(exploration, axtree)

    total_unique_elems = sum(
        len(deduped["explored_elements"]) for deduped, _ in exploration_pairs
    )

    # Global annotation map: (role, name) → annotation string
    global_annotations: dict = {}

    exploration_annotated = 0
    if exploration_pairs:
        with tqdm(
            total=len(exploration_pairs),
            desc="  🔍 Annotating explorations",
            unit="exploration",
            bar_format="  {l_bar}{bar:30}{r_bar}",
            colour="blue",
        ) as pbar2:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_to_axtree = {
                    pool.submit(
                        exploration_annotator.annotate_exploration, deduped_exp, axtree
                    ): axtree
                    for deduped_exp, axtree in exploration_pairs
                }

                for future in as_completed(future_to_axtree):
                    try:
                        annotated_exp = future.result()
                        # Accumulate into global dict
                        for e in annotated_exp.get("explored_elements", []):
                            ann = e.get("annotation", "")
                            if ann:
                                key = (e.get("role", "").lower(), (e.get("name") or "").lower()[:60])
                                global_annotations[key] = ann
                        pbar2.set_postfix_str(f"✓ {len(global_annotations)} unique annotated")
                    except Exception as e:
                        _safe_print(f"    ⚠ Exploration annotation error: {e}")
                    pbar2.update(1)

        # Global write-back: apply annotations to ALL explorations (including those
        # whose elements were all deduplicated away and never sent for annotation)
        for exploration in all_explorations_for_writeback:
            for elem in exploration.get("explored_elements", []):
                key = (elem.get("role", "").lower(), (elem.get("name") or "").lower()[:60])
                ann = global_annotations.get(key, "")
                if ann:
                    elem["annotation"] = ann
                    exploration_annotated += 1

    # Save
    anno_dir = output_dir / "annotated"
    anno_dir.mkdir(exist_ok=True)
    with open(anno_dir / "annotated_trajectories.json", "w") as f:
        json.dump(trajectories, f, indent=2)

    return trajectories, annotated_count, exploration_annotated, total_unique_elems


# ──────────────────────────────────────────────────────────────────────────────
# Stage 3: Parallel Rejection
# ──────────────────────────────────────────────────────────────────────────────

def _reject_parallel(config, trajectories, output_dir):
    """Run rejection filter on all trajectories with progress."""
    from webos_scrapper.annotation.rejector import SampleRejector
    client = config.get_openai_client()
    rejector = SampleRejector(
        config.rejector, client,
        max_workers=config.parallel.max_llm_workers,
    )

    total_steps = sum(len(t.get("steps", [])) for t in trajectories)
    total_rejected = 0
    total_kept = 0

    with tqdm(
        total=len(trajectories),
        desc="  🗑️  Rejecting",
        unit="traj",
        bar_format="  {l_bar}{bar:30}{r_bar}",
        colour="red",
    ) as pbar:
        for i, traj in enumerate(trajectories):
            traj = rejector.filter_trajectory(traj)
            trajectories[i] = traj
            stats = traj.get("rejection_stats", {})
            total_rejected += stats.get("rejected", 0)
            total_kept += stats.get("kept", 0)
            pbar.set_postfix_str(f"kept {total_kept} │ rejected {total_rejected}")
            pbar.update(1)

    rejection_dir = output_dir / "rejected"
    rejection_dir.mkdir(exist_ok=True)
    with open(rejection_dir / "after_rejection.json", "w") as f:
        json.dump(trajectories, f, indent=2)

    return trajectories, total_kept, total_rejected


# ──────────────────────────────────────────────────────────────────────────────
# Stage 4: Parallel Verification
# ──────────────────────────────────────────────────────────────────────────────

def _verify_parallel(config, trajectories, output_dir):
    """Run dual-LLM verification on all trajectories with progress."""
    from webos_scrapper.annotation.verifier import AnnotationVerifier
    client = config.get_openai_client()
    verifier = AnnotationVerifier(
        config.verifier, client,
        max_workers=config.parallel.max_llm_workers,
    )

    total_verified = 0
    total_rejected_v = 0

    with tqdm(
        total=len(trajectories),
        desc="  ✅ Verifying",
        unit="traj",
        bar_format="  {l_bar}{bar:30}{r_bar}",
        colour="yellow",
    ) as pbar:
        for i, traj in enumerate(trajectories):
            traj = verifier.verify_trajectory(traj)
            trajectories[i] = traj
            stats = traj.get("verification_stats", {})
            total_verified += stats.get("verified", 0)
            total_rejected_v += stats.get("rejected", 0)
            pbar.set_postfix_str(f"✓ {total_verified} │ ✗ {total_rejected_v}")
            pbar.update(1)

    verified_dir = output_dir / "verified"
    verified_dir.mkdir(exist_ok=True)
    with open(verified_dir / "after_verification.json", "w") as f:
        json.dump(trajectories, f, indent=2)

    return trajectories, total_verified, total_rejected_v


# ──────────────────────────────────────────────────────────────────────────────
# Main Pipeline Orchestrator
# ──────────────────────────────────────────────────────────────────────────────

def run_pipeline(config: PipelineConfig):
    """Run the complete WebOSScrapper pipeline with parallelism and progress bars."""
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline_start = time.time()

    has_llm = bool(config.api_key and not config.skip_annotation)

    # ── Header ────────────────────────────────────────────────────────────
    print()
    print("  ╔══════════════════════════════════════════════════════════════╗")
    print("  ║  🖥️  WebOSScrapper v2 — Pipeline                           ║")
    print("  ╚══════════════════════════════════════════════════════════════╝")
    print()
    print(f"  🌐 URL:             {config.url}")
    print(f"  🎬 Trajectories:    {config.trajectory.num_trajectories}")
    print(f"  📏 Max steps:       {config.trajectory.max_steps_per_trajectory}")
    print(f"  🔍 Explore every:   {config.trajectory.explore_interval} steps")
    print(f"  🤖 LLM:             {'✓ Enabled' if has_llm else '✗ Disabled'}")
    if has_llm:
        print(f"  📝 Annotation model: {config.annotator.model}")
        expl_model = config.exploration_annotator.model
        if expl_model != config.annotator.model:
            print(f"  🔍 Exploration model: {expl_model}")
    print(f"  👁️  Headless:        {'Yes' if config.crawler.headless else 'No'}")
    print(f"  🔀 Browser agents:  {config.parallel.max_browser_agents}")
    print(f"  🔀 LLM workers:    {config.parallel.max_llm_workers}")
    traj_mode = config.trajectory.mode
    mode_labels = {"css": "📄 CSS Selector", "llm_agent": "🤖 Online VLM Agent"}
    print(f"  🎯 Trajectory mode: {mode_labels.get(traj_mode, traj_mode)}")
    print(f"  💾 Output:          {config.output_dir}")

    # Build stages list
    stages = []
    stages.append(("Crawl + Explore", "🌐"))
    stages.append(("Deduplication", "🧹"))
    if has_llm:
        stages.append(("LLM Annotation", "🏷️"))
        if not config.skip_rejection:
            stages.append(("Rejection Filter", "🗑️"))
        if not config.skip_verification:
            stages.append(("Verification", "✅"))
    if not config.skip_task_generation:
        stages.append(("Task Generation", "📝"))
    stages.append(("Dataset Assembly", "📦"))

    print()
    pipeline_str = " → ".join(f"{e} {n}" for n, e in stages)
    print(f"  📋 Pipeline: {pipeline_str}")

    # Track timing per stage
    stage_times = {}

    # Build strategies based on trajectory mode
    import random
    traj_mode = config.trajectory.mode
    strategies = []

    if traj_mode == "llm_agent":
        if not config.api_key:
            raise SystemExit(
                "trajectory mode 'llm_agent' requires an API key "
                "(--api-key or the LLM_API_KEY env var)."
            )
        site_config = get_site_config(config.url)
        objectives = list(site_config["objectives"])
        if not objectives:
            raise SystemExit(
                "trajectory mode 'llm_agent' requires trajectory objectives "
                "(ONLINE_OBJECTIVES), which were pruned from this repository."
            )
        random.shuffle(objectives)
        selected = objectives[:config.trajectory.num_trajectories]
        for obj in selected:
            agent = LLMTrajectoryAgent(
                model=config.trajectory.agent_model,
                temperature=config.trajectory.agent_temperature,
                use_vision=config.trajectory.agent_use_vision,
            )
            client = config.get_openai_client()
            strategies.append(VLMStrategy(
                obj, agent, client, site_config,
                max_steps=config.trajectory.max_steps_per_trajectory,
            ))
        print(f"  🤖 Online VLM agent: {len(strategies)} objectives queued")
        print(f"     Site: {site_config['name']}  (detected from {config.url})")
        print(f"     Model: {config.trajectory.agent_model}")
        print(f"     Vision: {'✓' if config.trajectory.agent_use_vision else '✗'}")
        crawl_desc, crawl_colour = "🤖 Online Agent", "magenta"

    elif traj_mode == "css":
        traj_file = config.trajectory.trajectories_file
        if not traj_file:
            traj_file = "trajectories/win11_css_500.jsonl"
        with open(traj_file) as f:
            lines = f.read().strip().split("\n")
        all_trajs = [json.loads(line) for line in lines]
        selected = all_trajs[:config.trajectory.num_trajectories]
        for t in selected:
            strategies.append(CSSStrategy(t["id"], t["task"], t["steps"]))
        print(f"  📄 CSS trajectories: {len(strategies)} loaded from {traj_file}")
        crawl_desc, crawl_colour = "📄 CSS Selector", "cyan"

    else:
        raise SystemExit(
            f"unknown trajectory mode: {traj_mode!r} "
            "(choose 'css' or 'llm_agent')"
        )

    # ══════════════════════════════════════════════════════════════════════
    # STAGE 1: Parallel Crawling + Exploration (unified runner)
    # ══════════════════════════════════════════════════════════════════════
    stage_num = 1
    _stage_header(stage_num, "🌐", f"Parallel Crawling ({config.parallel.max_browser_agents} agents)")
    t0 = time.time()

    trajectories = _crawl_parallel(config, strategies, output_dir, desc=crawl_desc, colour=crawl_colour)

    # Save raw trajectories
    raw_dir = output_dir / "raw_trajectories"
    raw_dir.mkdir(exist_ok=True)
    with open(raw_dir / "all_trajectories.json", "w") as f:
        json.dump(trajectories, f, indent=2)

    total_steps = sum(len(t.get("steps", [])) for t in trajectories)
    explorations = sum(
        1 for t in trajectories for s in t.get("steps", [])
        if s.get("exploration")
    )
    stage_times["Crawling"] = time.time() - t0
    print(f"  ✓ {len(trajectories)} trajectories, {total_steps} steps, "
          f"{explorations} explorations ({_format_time(stage_times['Crawling'])})")

    # ── Merge VLM parse stats from all online trajectories ─────────────
    vlm_stats_merged = None
    if traj_mode == "llm_agent":
        vlm_stats_merged = {
            "extract_strategy": {
                "direct_parse": 0, "think_strip": 0, "json_fence": 0,
                "any_fence": 0, "regex_scan": 0, "brace_scan": 0,
                "all_failed": 0,
            },
            "attempts_total": 0, "attempts_success": 0, "attempts_failed": 0,
            "steps_total": 0, "steps_succeeded": 0, "steps_failed": 0,
            "success_on_attempt": {"0": 0, "1": 0, "2": 0},
            "validation_errors": 0, "key_rejections": 0,
            "invalid_key": 0, "invalid_action_type": 0,
            "fallback_triggered": 0,
            "action_types": {},
        }
        for t in trajectories:
            ts = t.get("vlm_parse_stats")
            if not ts:
                continue
            for k in ("attempts_total", "attempts_success", "attempts_failed",
                      "steps_total", "steps_succeeded", "steps_failed",
                      "validation_errors", "key_rejections", "invalid_key",
                      "invalid_action_type", "fallback_triggered"):
                vlm_stats_merged[k] += ts.get(k, 0)
            for s_key in ts.get("extract_strategy", {}):
                vlm_stats_merged["extract_strategy"][s_key] = (
                    vlm_stats_merged["extract_strategy"].get(s_key, 0)
                    + ts["extract_strategy"].get(s_key, 0)
                )
            for a_key in ("0", "1", "2"):
                vlm_stats_merged["success_on_attempt"][a_key] += (
                    ts.get("success_on_attempt", {}).get(a_key, 0)
                )
            for at, cnt in ts.get("action_types", {}).items():
                vlm_stats_merged["action_types"][at] = (
                    vlm_stats_merged["action_types"].get(at, 0) + cnt
                )

        # Compute derived rates
        tot = vlm_stats_merged["attempts_total"]
        succ = vlm_stats_merged["attempts_success"]
        steps_t = vlm_stats_merged["steps_total"]
        steps_s = vlm_stats_merged["steps_succeeded"]
        vlm_stats_merged["parse_success_rate"] = round(succ / tot * 100, 1) if tot else 0.0
        vlm_stats_merged["direct_parse_rate"] = round(
            vlm_stats_merged["extract_strategy"]["direct_parse"] / succ * 100, 1
        ) if succ else 0.0
        vlm_stats_merged["retry_rate"] = round(
            (tot - steps_t) / steps_t * 100, 1
        ) if steps_t else 0.0
        vlm_stats_merged["step_success_rate"] = round(
            steps_s / steps_t * 100, 1
        ) if steps_t else 0.0

    if not trajectories:
        print("\n  ❌ No trajectories collected. Stopping pipeline.")
        return

    # ══════════════════════════════════════════════════════════════════════
    # STAGE 1.5: Deduplication — remove repetitive steps before annotation
    # ══════════════════════════════════════════════════════════════════════
    stage_num += 1
    _stage_header(stage_num, "🧹", "Step Deduplication")
    t0 = time.time()

    # Preserve ALL exploration data before deduplication (for task generation)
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

    # Image-based deduplication — compares perceptual hashes of screenshot
    # crops so the same button on a slightly different background is caught.
    from webos_scrapper.deduplication.image_dedup import deduplicate_trajectories
    screenshots_dir = str(output_dir / "screenshots")
    trajectories, dedup_stats = deduplicate_trajectories(
        trajectories,
        screenshots_dir=screenshots_dir,
        element_hash_threshold=10,   # pHash hamming distance for element crop
        screen_hash_threshold=20,    # pHash hamming distance for full screen
        require_same_action_role=True,
        per_trajectory=True,         # Only dedup within each trajectory, not across
    )

    # Store preserved explorations for later use in task generation
    preserved_explorations = all_explorations

    removed = dedup_stats["total_before"] - dedup_stats["kept"]
    stage_times["Dedup"] = time.time() - t0
    dup_text = dedup_stats.get("dup_interaction_text", 0)
    dup_crop = dedup_stats.get("dup_element_crop", 0)
    dup_axtree = dedup_stats.get("dup_axtree", 0)
    print(f"  ✓ {dedup_stats['total_before']} total steps → {dedup_stats['kept']} unique "
          f"(removed {removed}: "
          f"{dup_text} duplicate interactions, "
          f"{dup_crop} duplicate element crops, "
          f"{dup_axtree} duplicate screens) "
          f"({_format_time(stage_times['Dedup'])})")

    # Update totals after dedup
    total_steps = sum(len(t.get("steps", [])) for t in trajectories)

    # ══════════════════════════════════════════════════════════════════════
    # STAGE 2: Parallel LLM Annotation
    # ══════════════════════════════════════════════════════════════════════
    annotated_count = 0
    exploration_annotated = 0
    if has_llm:
        stage_num += 1
        _stage_header(stage_num, "🏷️", f"Parallel Annotation ({config.parallel.max_llm_workers} workers)")
        t0 = time.time()

        trajectories, annotated_count, exploration_annotated, unique_elems = _annotate_parallel(
            config, trajectories, output_dir, preserved_explorations=preserved_explorations
        )

        stage_times["Annotation"] = time.time() - t0
        print(f"  ✓ {annotated_count}/{total_steps} steps annotated "
              f"({_format_time(stage_times['Annotation'])})")
        if unique_elems:
            print(f"  ✓ {exploration_annotated}/{unique_elems} unique exploration elements annotated "
                  f"(model: {config.exploration_annotator.model})")
    else:
        print("\n  ⏭️  Skipping LLM stages (no API key)")

    # ══════════════════════════════════════════════════════════════════════
    # STAGE 3: Rejection Filter
    # ══════════════════════════════════════════════════════════════════════
    rejection_kept = total_steps
    rejection_rejected = 0
    if has_llm and not config.skip_rejection:
        stage_num += 1
        _stage_header(stage_num, "🗑️", "Rejection Filter (rule + LLM)")
        t0 = time.time()

        trajectories, rejection_kept, rejection_rejected = _reject_parallel(
            config, trajectories, output_dir
        )

        stage_times["Rejection"] = time.time() - t0
        print(f"  ✓ Kept {rejection_kept}, rejected {rejection_rejected} "
              f"({_format_time(stage_times['Rejection'])})")
    elif has_llm:
        print("\n  ⏭️  Skipping rejection (--skip-rejection)")

    # ══════════════════════════════════════════════════════════════════════
    # STAGE 4: Dual-LLM Verification
    # ══════════════════════════════════════════════════════════════════════
    verify_passed = 0
    verify_failed = 0
    if has_llm and not config.skip_verification:
        stage_num += 1
        _stage_header(stage_num, "✅", "Dual-LLM Verification (2× checks)")
        t0 = time.time()

        trajectories, verify_passed, verify_failed = _verify_parallel(
            config, trajectories, output_dir
        )

        stage_times["Verification"] = time.time() - t0
        print(f"  ✓ Verified {verify_passed}, failed {verify_failed} "
              f"({_format_time(stage_times['Verification'])})")
    elif has_llm:
        print("\n  ⏭️  Skipping verification (--skip-verification)")

    # ══════════════════════════════════════════════════════════════════════
    # STAGE 5: Task Generation
    # ══════════════════════════════════════════════════════════════════════
    task_stats = None
    if not config.skip_task_generation:
        stage_num += 1
        _stage_header(stage_num, "📝", "Training Task Generation")
        t0 = time.time()

        from webos_scrapper.annotation.task_gen import TaskGenerator
        generator = TaskGenerator(config.task_generator)

        # If LLM annotation ran but verification was skipped, mark annotated+non-rejected as verified
        if has_llm and config.skip_verification:
            for traj in trajectories:
                for step in traj.get("steps", []):
                    if step.get("annotation") and not step.get("rejected", False):
                        step["verified"] = True

        tasks_dir = output_dir / "training_tasks"
        task_stats, all_tasks = generator.generate_tasks(
            trajectories,
            config.crawler.viewport_width,
            config.crawler.viewport_height,
            str(tasks_dir),
            preserved_explorations=preserved_explorations,  # Pass preserved exploration data
        )

        stage_times["Task Gen"] = time.time() - t0
        # Count all task types including exploration
        grounding = task_stats.get('grounding_tasks', 0)
        bbox = task_stats.get('grounding_bbox_tasks', 0)
        caption = task_stats.get('captioning_tasks', 0)
        explore_ground = task_stats.get('exploration_grounding_tasks', 0)
        explore_caption = task_stats.get('exploration_captioning_tasks', 0)
        elem_ident = task_stats.get('element_identification_tasks', 0)
        total_tasks = grounding + bbox + caption + explore_ground + explore_caption + elem_ident

        usable = task_stats.get('usable_steps', 0)
        skipped_bbox = task_stats.get('skipped_no_bbox', 0)
        print(f"  ✓ Generated {total_tasks} tasks from {usable} steps "
              f"(ground={grounding}, bbox={bbox}, caption={caption}) "
              f"({_format_time(stage_times['Task Gen'])})")
        if explore_ground or explore_caption or elem_ident:
            print(f"  ℹ Exploration tasks: ground={explore_ground}, "
                  f"caption={explore_caption}, elem_id={elem_ident}")
        # Show exploration quality stats
        skipped_dup = task_stats.get('exploration_skipped_duplicate', 0)
        skipped_generic = task_stats.get('exploration_skipped_generic', 0)
        skipped_no_name = task_stats.get('exploration_skipped_no_name', 0)
        skipped_invalid = task_stats.get('exploration_skipped_invalid', 0)
        total_skipped = skipped_dup + skipped_generic + skipped_no_name + skipped_invalid
        if total_skipped:
            print(f"  ℹ Exploration filtered: {total_skipped} elements "
                  f"(dup={skipped_dup}, generic={skipped_generic}, "
                  f"no_name={skipped_no_name}, invalid={skipped_invalid})")
        if skipped_bbox:
            print(f"  ℹ Skipped {skipped_bbox} steps (no bbox — keyboard/type actions)")
    else:
        print("\n  ⏭️  Skipping task generation")

    # ══════════════════════════════════════════════════════════════════════
    # STAGE 6: Dataset Assembly
    # ══════════════════════════════════════════════════════════════════════
    stage_num += 1
    _stage_header(stage_num, "📦", "Dataset Assembly")
    t0 = time.time()

    dataset = _assemble_dataset(trajectories, config)
    dataset_path = output_dir / "final_dataset"
    dataset_path.mkdir(exist_ok=True)

    with open(dataset_path / "dataset.json", "w") as f:
        json.dump(dataset, f, indent=2)

    stage_times["Assembly"] = time.time() - t0
    print(f"  ✓ Saved → {dataset_path / 'dataset.json'} "
          f"({_format_time(stage_times['Assembly'])})")

    # ══════════════════════════════════════════════════════════════════════
    # Summary Table
    # ══════════════════════════════════════════════════════════════════════
    elapsed = time.time() - pipeline_start

    print()
    print("  ╔══════════════════════════════════════════════════════════════╗")
    print("  ║  🎉 PIPELINE COMPLETE                                      ║")
    print("  ╚══════════════════════════════════════════════════════════════╝")

    # ── VLM Parse Statistics (online mode only) ─────────────────────────
    if vlm_stats_merged and vlm_stats_merged["steps_total"] > 0:
        vs = vlm_stats_merged
        print()
        print("  ┌─────────────────────────────────────────────────────────────┐")
        print("  │               VLM PARSE STATISTICS                         │")
        print("  ├──────────────────────┬──────────────────────────────────────┤")
        print(f"  │ API calls            │ {vs['attempts_total']:>36d} │")
        print(f"  │ Parse successes      │ {vs['attempts_success']:>36d} │")
        print(f"  │ Parse failures       │ {vs['attempts_failed']:>36d} │")
        print(f"  │ Parse success rate   │ {vs['parse_success_rate']:>35.1f}% │")
        print(f"  │ Steps attempted      │ {vs['steps_total']:>36d} │")
        print(f"  │ Steps succeeded      │ {vs['steps_succeeded']:>36d} │")
        print(f"  │ Steps failed (⚠)     │ {vs['steps_failed']:>36d} │")
        print(f"  │ Step success rate    │ {vs['step_success_rate']:>35.1f}% │")
        print(f"  │ Retry rate           │ {vs['retry_rate']:>35.1f}% │")
        print("  ├──────────────────────┼──────────────────────────────────────┤")
        print("  │          EXTRACTION STRATEGY BREAKDOWN                     │")
        print("  ├──────────────────────┼──────────────────────────────────────┤")
        strats = vs['extract_strategy']
        succ = vs['attempts_success'] or 1
        for name, count in sorted(strats.items(), key=lambda x: -x[1]):
            if count == 0 and name != "all_failed":
                continue
            pct = round(count / succ * 100, 1) if name != "all_failed" else 0
            label = {
                "direct_parse": "① Direct JSON",
                "think_strip": "② Think-strip",
                "json_fence": "③ ```json fence",
                "any_fence": "④ Any ``` fence",
                "regex_scan": "⑤ Regex scan",
                "brace_scan": "⑥ Brace {…} scan",
                "all_failed": "✗ All 6 failed",
            }.get(name, name)
            if name == "all_failed":
                print(f"  │ {label:<20s} │ {count:>36d} │")
            else:
                print(f"  │ {label:<20s} │ {count:>26d} ({pct:>5.1f}%) │")
        print(f"  │ Direct parse rate   │ {vs['direct_parse_rate']:>35.1f}% │")
        print("  ├──────────────────────┼──────────────────────────────────────┤")
        print("  │          SUCCESS BY ATTEMPT #                              │")
        print("  ├──────────────────────┼──────────────────────────────────────┤")
        for a_idx in ("0", "1", "2"):
            cnt = vs['success_on_attempt'].get(a_idx, 0)
            label = {"0": "1st try (no retry)", "1": "2nd try (1 retry)", "2": "3rd try (2 retries)"}
            print(f"  │ {label[a_idx]:<20s} │ {cnt:>36d} │")
        if vs['validation_errors'] or vs['key_rejections'] or vs['invalid_key'] or vs['invalid_action_type']:
            print("  ├──────────────────────┼──────────────────────────────────────┤")
            print("  │          ERROR BREAKDOWN                                  │")
            print("  ├──────────────────────┼──────────────────────────────────────┤")
            if vs['key_rejections']:
                print(f"  │ Ctrl shortcut blocked│ {vs['key_rejections']:>36d} │")
            if vs['invalid_key']:
                print(f"  │ Invalid key combo    │ {vs['invalid_key']:>36d} │")
            if vs['invalid_action_type']:
                print(f"  │ Invalid action type  │ {vs['invalid_action_type']:>36d} │")
            if vs['validation_errors']:
                print(f"  │ Other validation err │ {vs['validation_errors']:>36d} │")
        if vs['action_types']:
            print("  ├──────────────────────┼──────────────────────────────────────┤")
            print("  │          ACTION TYPE DISTRIBUTION                         │")
            print("  ├──────────────────────┼──────────────────────────────────────┤")
            for at, cnt in sorted(vs['action_types'].items(), key=lambda x: -x[1]):
                pct = round(cnt / vs['steps_succeeded'] * 100, 1) if vs['steps_succeeded'] else 0
                print(f"  │ {at:<20s} │ {cnt:>26d} ({pct:>5.1f}%) │")
        print("  └──────────────────────┴──────────────────────────────────────┘")
        print()
    print()

    # Stats table
    print("  ┌─────────────────────────────────────────────────────────────┐")
    print("  │                        RESULTS                             │")
    print("  ├──────────────────────┬──────────────────────────────────────┤")
    print(f"  │ Total time           │ {_format_time(elapsed):>36s} │")
    print(f"  │ URL                  │ {config.url[:36]:>36s} │")
    print(f"  │ Trajectories         │ {len(trajectories):>36d} │")
    print(f"  │ Total steps          │ {total_steps:>36d} │")
    print(f"  │ Explorations         │ {explorations:>36d} │")
    print(f"  │ Deduped (removed)    │ {removed:>36d} │")
    print(f"  │ Unique steps (kept)  │ {dedup_stats['kept']:>36d} │")
    if has_llm:
        print(f"  │ Annotated            │ {annotated_count:>36d} │")
        if not config.skip_rejection:
            print(f"  │ Rejected             │ {rejection_rejected:>36d} │")
            print(f"  │ Kept after rejection  │ {rejection_kept:>36d} │")
        if not config.skip_verification:
            print(f"  │ Verified             │ {verify_passed:>36d} │")
    if task_stats and not config.skip_task_generation:
        grounding = task_stats.get('grounding_tasks', 0)
        bbox = task_stats.get('grounding_bbox_tasks', 0)
        caption = task_stats.get('captioning_tasks', 0)
        explore_ground = task_stats.get('exploration_grounding_tasks', 0)
        explore_caption = task_stats.get('exploration_captioning_tasks', 0)
        elem_ident = task_stats.get('element_identification_tasks', 0)
        total_tasks = grounding + bbox + caption + explore_ground + explore_caption + elem_ident
        exploration_tasks = explore_ground + explore_caption + elem_ident
        print(f"  │ Training tasks       │ {total_tasks:>36d} │")
        if exploration_tasks:
            print(f"  │   (from exploration) │ {exploration_tasks:>36d} │")
    print("  ├──────────────────────┴──────────────────────────────────────┤")
    print("  │                   STAGE TIMING                             │")
    print("  ├──────────────────────┬──────────────────────────────────────┤")
    for stage_name, stage_time in stage_times.items():
        pct = (stage_time / elapsed * 100) if elapsed > 0 else 0
        bar_len = int(pct / 100 * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        timing_str = f"{bar} {_format_time(stage_time)} ({pct:.0f}%)"
        print(f"  │ {stage_name:<20s} │ {timing_str:>36s} │")
    print("  └──────────────────────┴──────────────────────────────────────┘")
    print()
    print(f"  💾 Output: {output_dir}")
    print()

    # Save summary
    summary = {
        "elapsed_seconds": elapsed,
        "url": config.url,
        "trajectories": len(trajectories),
        "total_steps": total_steps,
        "explorations": explorations,
        "annotated": annotated_count,
        "rejected": rejection_rejected,
        "kept": rejection_kept,
        "verified": verify_passed,
        "stage_times": {k: round(v, 2) for k, v in stage_times.items()},
        "stages_run": [n for n, _ in stages],
    }
    if vlm_stats_merged:
        summary["vlm_parse_stats"] = vlm_stats_merged
        # Also save dedicated stats file for easy analysis
        with open(output_dir / "vlm_parse_stats.json", "w") as f:
            json.dump(vlm_stats_merged, f, indent=2)
    with open(output_dir / "pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def _assemble_dataset(trajectories, config):
    """Assemble the final dataset, filtering out rejected/unverified steps and empty trajectories."""
    # Filter out rejected steps from the final dataset
    for traj in trajectories:
        traj["steps"] = [
            s for s in traj.get("steps", [])
            if not s.get("rejected", False)
        ]
    # Remove trajectories with no remaining steps
    trajectories = [t for t in trajectories if t.get("steps")]

    total_steps = sum(len(t.get("steps", [])) for t in trajectories)
    total_explorations = sum(
        1 for t in trajectories for s in t.get("steps", [])
        if s.get("exploration")
    )
    total_verified = sum(
        1 for t in trajectories for s in t.get("steps", [])
        if s.get("verified", False)
    )

    dataset = {
        "metadata": {
            "url": config.url,
            "viewport": {
                "width": config.crawler.viewport_width,
                "height": config.crawler.viewport_height,
            },
            "num_trajectories": len(trajectories),
            "total_steps": total_steps,
            "total_explorations": total_explorations,
            "total_verified": total_verified,
        },
        "trajectories": trajectories,
    }
    return dataset


# ──────────────────────────────────────────────────────────────────────────────
# CLI (backward-compatible)
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="WebOSScrapper v2 — OS-like Website Scraping & Annotation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick crawl test (no LLM)
  python -m webos_scrapper.run_pipeline --num-trajectories 1 --skip-annotation

  # Full 6-stage pipeline with YAML config
  python main.py

  # Full run with parallelism
  python -m webos_scrapper.run_pipeline --num-trajectories 10 \\
    --browser-agents 3 --llm-workers 5

  # Skip specific stages
  python -m webos_scrapper.run_pipeline --skip-rejection --skip-verification
        """,
    )

    parser.add_argument("--url", type=str, default="https://dustinbrett.com/",
                        help="Target URL (default: https://dustinbrett.com/)")
    parser.add_argument("--num-trajectories", type=int, default=10,
                        help="Number of trajectories (default: 10, max: 10)")
    parser.add_argument("--max-steps", type=int, default=10,
                        help="Max steps per trajectory (default: 10)")
    parser.add_argument("--explore-interval", type=int, default=3,
                        help="Explore every N steps (default: 3)")
    parser.add_argument("--trajectory-mode", type=str, default="css",
                        choices=["css", "llm_agent"],
                        help="Trajectory mode: 'css' (selector trajectories file) | "
                             "'llm_agent' (online VLM adaptive)")
    parser.add_argument("--agent-model", type=str, default=None,
                        help="VLM model for trajectory agent (default: from config)")

    # LLM
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--api-base", type=str, default=None)
    parser.add_argument("--model", type=str, default=None,
                        help="LLM model for step annotation, rejection, and verification")
    parser.add_argument("--exploration-model", type=str, default=None,
                        help="LLM model for exploration element annotation "
                             "(defaults to --model if not set)")
    parser.add_argument("--exploration-batch-size", type=int, default=5,
                        help="Elements per LLM call during exploration annotation "
                             "(default: 5 — lower = more accurate, more calls)")
    parser.add_argument("--exploration-parallel-batches", type=int, default=16,
                        help="Parallel LLM batch calls per exploration "
                             "(default: 16 — all batches from one exploration run concurrently)")
    parser.add_argument("--skip-annotation", action="store_true")
    parser.add_argument("--skip-rejection", action="store_true")
    parser.add_argument("--skip-verification", action="store_true")
    parser.add_argument("--skip-task-generation", action="store_true")

    # Parallelism
    parser.add_argument("--browser-agents", type=int, default=3,
                        help="Number of parallel browser agents (default: 3)")
    parser.add_argument("--llm-workers", type=int, default=5,
                        help="Number of parallel LLM workers (default: 5)")

    # Browser
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--no-headless", action="store_false", dest="headless")
    parser.add_argument("--viewport-width", type=int, default=1280)
    parser.add_argument("--viewport-height", type=int, default=720)

    # Output
    parser.add_argument("--output-dir", type=str, default="./dataset")

    args = parser.parse_args()

    # Build config from CLI args
    from webos_scrapper.core.config import (
        RejectorConfig, VerifierConfig, TaskGeneratorConfig, ParallelConfig
    )

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    # Only clear API key for annotation skip if NOT using LLM agent mode
    if args.skip_annotation and args.trajectory_mode != "llm_agent":
        api_key = ""

    model = args.model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
    # Exploration model: use --exploration-model if set, else fall back to --model
    exploration_model = args.exploration_model or model

    config = PipelineConfig(
        url=args.url,
        api_key=api_key,
        api_base_url=args.api_base,
        output_dir=args.output_dir,
        skip_annotation=args.skip_annotation,
        skip_rejection=args.skip_rejection,
        skip_verification=args.skip_verification,
        skip_task_generation=args.skip_task_generation,
        crawler=CrawlerConfig(
            viewport_width=args.viewport_width,
            viewport_height=args.viewport_height,
            headless=args.headless,
        ),
        trajectory=TrajectoryConfig(
            num_trajectories=args.num_trajectories,
            max_steps_per_trajectory=args.max_steps,
            explore_interval=args.explore_interval,
            mode=args.trajectory_mode,
            agent_model=args.agent_model or "gpt-4o-mini",
        ),
        annotator=AnnotatorConfig(model=model),
        exploration_annotator=ExplorationAnnotatorConfig(
            model=exploration_model,
            batch_size=args.exploration_batch_size,
            max_parallel_batches=args.exploration_parallel_batches,
        ),
        rejector=RejectorConfig(model=model),
        verifier=VerifierConfig(model_1=model, model_2=model),
        task_generator=TaskGeneratorConfig(),
        parallel=ParallelConfig(
            max_browser_agents=args.browser_agents,
            max_llm_workers=args.llm_workers,
        ),
    )

    run_pipeline(config)


if __name__ == "__main__":
    main()
