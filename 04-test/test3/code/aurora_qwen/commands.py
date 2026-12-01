"""应用命令分派。命令行和配置工作流共用同一套实现。"""

from .knowledge import read_event_map


def execute(args, cfg):
    command = args.command
    if command == "self-test":
        from .tests import run_tests
        run_tests(args.lora_interface)
    elif command == "draw-flowcharts":
        from .flowcharts import generate
        generate(args.out)
    elif command in {"detect", "detect-batch"}:
        from .detection import run_detection
        run_detection(args, cfg)
    elif command == "bootstrap-review":
        from .dataset import bootstrap_reviews
        bootstrap_reviews(args.annotations, args.hints, args.out)
    elif command == "import-manual-labels":
        from .manual_input import import_manual_labels
        import_manual_labels(args.annotations, args.out, args.shape_kb, args.seed,
                             workers=getattr(args, "workers", 6))
    elif command == "queue-candidates":
        from .dataset import queue_candidates
        queue_candidates(args.reviews, args.runs, args.out, args.top_k)
    elif command == "split-data":
        from .dataset import split_dataset
        split_dataset(args.reviews, args.out, read_event_map(args.event_map), args.night_proxy, args.seed,
                      held_out_fraction=getattr(args, "held_out_fraction", 0.15))
    elif command == "split-by-version":
        from .paired_splits import split_by_version
        split_by_version(args.manifest, args.image_cards or cfg.paths["image_cards"], args.out,
                         all_versions=args.all_versions,
                         random_within_capture=getattr(args, "random_within_capture", False),
                         seed=getattr(args, "seed", 42))
    elif command == "prepare-training":
        from .dataset import prepare_training
        prepare_training(args.manifest, args.out, cfg, include_test_embedding=args.include_test_embedding)
    elif command == "evaluate":
        from .evaluation import evaluate
        evaluate(args.manifest, args.runs, args.split, args.top_k, args.out)
    elif command == "evaluate-retrieval":
        from .evaluation import evaluate_retrieval
        evaluate_retrieval(args, cfg)
    else:
        from .training import train
        train(args, cfg)
