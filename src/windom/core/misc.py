"""Miscellaneous training utilities (wandb init helper)."""
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    WANDB_AVAILABLE = False


def init_wandb(args):
    """Start a wandb run if --wandb was passed. Fall back to None on any failure."""
    if not getattr(args, "wandb", False) or not WANDB_AVAILABLE:
        return None
    try:
        kwargs = dict(
            project=args.wandb_project,
            name=args.wandb_run_name,
            entity=args.wandb_entity,
            tags=args.wandb_tags,
            config={k: v for k, v in vars(args).items() if not callable(v)},
        )
        if getattr(args, "wandb_resume_id", None):
            kwargs["id"] = args.wandb_resume_id
            kwargs["resume"] = "must"
        return wandb.init(**kwargs)
    except Exception as e:
        print(f"  WARN: wandb.init failed ({e}); continuing without wandb. "
              f"Run `wandb login` or set WANDB_API_KEY to enable.")
        return None
