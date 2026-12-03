#!/usr/bin/env python3
"""Batch Trajectory Harvester for 40 Stratified SWE-bench Tasks.

Collects multi-turn agent interaction trajectories across the 40 stratified tasks,
evaluates candidate patches with pytest verification in the sandbox, computes
deterministic PatchGRPO rewards, and saves trajectory groups for policy training.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from eval.run_task_e2e import DirectGemmaTransformersBackend
from eval.trajectory_harvester import TRAJECTORY_DIR, harvest_task_trajectories

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("batch_harvester")


def _resolve_teacher_model_id(model: str) -> str:
    raw_model = str(model or "").strip().removeprefix("openai/")
    try:
        from scripts.colab_patchgrpo_pipeline import resolve_hf_model_id

        return resolve_hf_model_id(raw_model)
    except Exception:
        return raw_model


def run_batch_harvest(
    tasks_jsonl: Path,
    output_dir: Path,
    group_size: int = 4,
    backend: str = "vllm",
    model: str = "openai/google/gemma-4-31B-it-qat-w4a16-ct",
    api_base: str = "http://localhost:8000/v1",
    api_key: str = "EMPTY",
    max_turns: int = 20,
    skip_existing: bool = True,
    system_prompt_path: str | Path | None = None,
    enable_thinking: bool = True,
    max_new_tokens: int = 4096,
    early_stop_on_pass: bool = True,
    max_tasks: int | None = None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(tasks_jsonl, encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]

    if max_tasks is not None and max_tasks > 0:
        tasks = tasks[:max_tasks]

    logger.info(f"Loaded {len(tasks)} tasks from {tasks_jsonl} for trajectory harvesting.")

    total_tasks = len(tasks)
    completed = 0
    skipped = 0
    chosen_tasks = 0

    pending_tasks = [
        t for t in tasks
        if not (
            skip_existing
            and (output_dir / f"{t['instance_id']}_trajectories.jsonl").exists()
            and (output_dir / f"{t['instance_id']}_trajectories.jsonl").stat().st_size > 0
        )
    ]

    shared_direct_gen = None
    if backend == "direct" and pending_tasks:
        resolved_model = _resolve_teacher_model_id(model)
        logger.info(
            f"Pre-loading shared teacher model '{resolved_model}' once for {len(pending_tasks)} pending task(s)..."
        )
        shared_direct_gen = DirectGemmaTransformersBackend(
            model_id=resolved_model,
            max_new_tokens=max_new_tokens,
            enable_thinking=enable_thinking,
        )

    for idx, task in enumerate(tasks, 1):
        instance_id = task["instance_id"]
        out_file = output_dir / f"{instance_id}_trajectories.jsonl"

        if skip_existing and out_file.exists() and out_file.stat().st_size > 0:
            logger.info(f"[{idx}/{total_tasks}] Skipping already harvested task: {instance_id}")
            skipped += 1
            continue

        logger.info(f"[{idx}/{total_tasks}] Harvesting trajectories for {instance_id} ({task['repo']})...")
        try:
            rollouts = harvest_task_trajectories(
                instance_id=instance_id,
                group_size=group_size,
                backend=backend,
                model=model,
                api_base=api_base,
                api_key=api_key,
                max_turns=max_turns,
                system_prompt_path=system_prompt_path,
                enable_thinking=enable_thinking,
                max_new_tokens=max_new_tokens,
                direct_generator=shared_direct_gen,
                early_stop_on_pass=early_stop_on_pass,
            )
            # Ensure copied to output_dir
            default_out = TRAJECTORY_DIR / f"{instance_id}_trajectories.jsonl"
            if default_out.exists() and default_out != out_file:
                out_file.write_text(default_out.read_text(encoding="utf-8"), encoding="utf-8")

            if any(r.get("cohort") == "chosen" for r in rollouts):
                chosen_tasks += 1
            completed += 1
            logger.info(f"[{idx}/{total_tasks}] Finished {instance_id} ({len(rollouts)} rollouts).")
        except Exception as exc:
            logger.error(f"[{idx}/{total_tasks}] Error harvesting {instance_id}: {exc}", exc_info=True)

    logger.info(
        f"Batch harvesting complete: {completed} new tasks harvested ({chosen_tasks} verified FAIL->PASS), "
        f"{skipped} skipped, total {completed + skipped}/{total_tasks} available in {output_dir}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch trajectory harvester for PatchGRPO")
    parser.add_argument(
        "--tasks-jsonl",
        type=Path,
        default=REPO_ROOT / "gemma-4-developer-agent" / "tasks_40_stratified.jsonl",
        help="Path to stratified tasks JSONL",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "trajectories" / "trajectories_colab_40",
        help="Directory to save harvested trajectories",
    )
    parser.add_argument("--group-size", type=int, default=4, help="Number of rollouts per task")
    parser.add_argument("--backend", choices=["vllm", "direct"], default="vllm")
    parser.add_argument("--model", type=str, default="openai/google/gemma-4-31B-it-qat-w4a16-ct")
    parser.add_argument("--api-base", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--system-prompt", type=str, default=None, help="Optional system prompt override (e.g. eval/prompts/rft_3stage_system.md)")
    parser.add_argument("--max-new-tokens", type=int, default=4096, help="Max new tokens per turn in direct mode (default: 4096)")
    parser.add_argument("--no-thinking", action="store_true", help="Disable Gemma 4 thinking mode during rollouts")
    parser.add_argument("--no-early-stop", action="store_true", help="Do not stop remaining rollouts early after a verified FAIL->PASS")
    parser.add_argument("--max-tasks", type=int, default=None, help="Limit number of tasks to harvest (e.g. 20 or 40)")
    parser.add_argument("--no-skip", action="store_true", help="Re-harvest existing tasks")
    args = parser.parse_args()

    run_batch_harvest(
        tasks_jsonl=args.tasks_jsonl,
        output_dir=args.output_dir,
        group_size=args.group_size,
        backend=args.backend,
        model=args.model,
        api_base=args.api_base,
        api_key="EMPTY",
        max_turns=args.max_turns,
        skip_existing=not args.no_skip,
        system_prompt_path=args.system_prompt,
        enable_thinking=(not args.no_thinking),
        max_new_tokens=args.max_new_tokens,
        early_stop_on_pass=(not args.no_early_stop),
        max_tasks=args.max_tasks,
    )
