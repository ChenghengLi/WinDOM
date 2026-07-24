"""Unified WinDOM command-line interface (Facade).

Thin argparse dispatcher over the training/evaluation module mains — no
duplicated logic: each subcommand forwards its remaining argv (including
``--help``) to the corresponding module's ``main(argv)``.

    python -m windom train-sft        --help
    python -m windom train-sfd4b      --help
    python -m windom train-sfd-ema    --help
    python -m windom train-grpo       --help
    python -m windom eval-own         --help
    python -m windom eval-screenspot  --help
    python -m windom eval-osworld-g   --help

Heavy dependencies (torch, transformers, trl) are only imported inside the
dispatch, after the subcommand is known, so the facade's own --help works in
a lightweight environment.
"""
import argparse
import importlib
import sys

# command → (module path, help text). Modules are imported lazily in main().
_COMMANDS = {
    "train-sft": (
        "windom.training.sft",
        "plain SFT baseline (also produces GRPO-init checkpoints)",
    ),
    "train-sfd4b": (
        "windom.training.sfd_4b",
        "SFD with frozen Qwen3.5-4B hint teacher (rejection sampling + reverse KL)",
    ),
    "train-sfd-ema": (
        "windom.training.sfd_self_ema",
        "SFD with EMA-of-student teacher (teacherless variant)",
    ),
    "train-grpo": (
        "windom.training.grpo",
        "GRPO RL on top of an SFT/SFD cold-start (TRL GRPOTrainer, GUI-G2 reward)",
    ),
    "eval-own": (
        "windom.evaluation.own_test",
        "held-out WinDOM test-set eval (point-in-bbox accuracy, greedy decoding)",
    ),
    "eval-screenspot": (
        "windom.evaluation.screenspot",
        "ScreenSpot-V2 / ScreenSpot-Pro eval (selected via --samples-json)",
    ),
    "eval-osworld-g": (
        "windom.evaluation.osworld_g",
        "OSWorld-G eval (MMInstruction/OSWorld-G from HuggingFace)",
    ),
}


def _facade_parser() -> argparse.ArgumentParser:
    epilog = "commands:\n" + "\n".join(
        f"  {cmd:<18}{help_}" for cmd, (_, help_) in _COMMANDS.items())
    return argparse.ArgumentParser(
        prog="windom",
        description="WinDOM unified CLI: training (SFT/SFD/GRPO) and evaluation. "
                    "All extra arguments are forwarded to the selected command.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        _facade_parser().print_help()
        return
    command, rest = argv[0], argv[1:]
    if command not in _COMMANDS:
        _facade_parser().error(
            f"unknown command {command!r} (choose from {', '.join(_COMMANDS)})")

    module_path, _ = _COMMANDS[command]
    mod = importlib.import_module(module_path)   # lazy: heavy imports happen here
    mod.main(rest)


if __name__ == "__main__":
    main()
