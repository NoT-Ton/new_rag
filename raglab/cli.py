from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .api import OpenRouter
from .core import Config, TokenCounter, read_json, read_jsonl


def setup(root=None):
    from dotenv import load_dotenv
    root = Path(root or Path.cwd()).resolve()
    if not (root / "config.json").exists():
        if (root.parent / "config.json").exists():
            root = root.parent
        else:
            raise ValueError("Run from the project root, or pass --root")
    load_dotenv(root / ".env", override=False)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return root, Config.load(root)


def readiness(root):
    pages = read_jsonl(root / "data/prepared/pages.jsonl")
    questions = read_jsonl(root / "data/review/questions.jsonl")
    glossary = read_jsonl(root / "data/review/glossary.jsonl")
    from .database import inspect_database
    try:
        db_status = inspect_database()
    except Exception as exc:
        db_status = {"schema_ready": False, "error_type": type(exc).__name__}
    return {"database": db_status, "api_key_available": bool(os.environ.get("OPENROUTER_API_KEY")),
        "pdf_files": len(list((root / "book").glob("*.pdf"))), "prepared_pages": len(pages),
        "vision_pages": sum(p.get("vision") is not None for p in pages),
        "reviewed_pages": sum(p.get("reviewed", False) for p in pages),
        "corpus_frozen": (root / "data/corpus.json").exists(), "index_ready": (root / "data/index.json").exists(),
        "glossary_entries": len(glossary), "glossary_reviewed": sum(t.get("reviewed", False) for t in glossary),
        "gold_drafts": len(questions), "gold_reviewed": sum(q.get("reviewed", False) for q in questions),
        "gold_frozen": (root / "data/gold.json").exists(), "test_locked": (root / "data/test_lock.json").exists()}


def main():
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Thai textbook RAG experiment lab")
    parser.add_argument("--root", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    commands.add_parser("db-init")
    commands.add_parser("db-status")
    commands.add_parser("sync-prepared")
    p = commands.add_parser("local-db")
    p.add_argument("action", choices=["setup", "start", "stop", "status"])
    p = commands.add_parser("prepare")
    p.add_argument("--no-render", action="store_true")
    commands.add_parser("tokenizers")
    for name in ("vision", "glossary", "draft-gold", "embed"):
        p = commands.add_parser(name)
        p.add_argument("--batch", required=True)
        if name in ("vision", "draft-gold"):
            p.add_argument("--limit", type=int)
    commands.add_parser("freeze-corpus")
    commands.add_parser("freeze-gold")
    commands.add_parser("lock-test")
    p = commands.add_parser("estimate")
    p.add_argument("--questions", type=int, default=30)
    p.add_argument("--ablation", action="store_true")
    p = commands.add_parser("run")
    p.add_argument("--run-id", required=True)
    p.add_argument("--batch", required=True)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--limit", type=int)
    p.add_argument("--ablation", action="store_true")
    for name in ("blind-review", "report"):
        p = commands.add_parser(name)
        p.add_argument("--run-id", required=True)
        if name == "report":
            p.add_argument("--preliminary", action="store_true")
    p = commands.add_parser("ledger")
    p.add_argument("--batch")
    args = parser.parse_args()
    root, config = setup(args.root)
    from .ingest import prepare_native, vision_extract, freeze_corpus, draft_glossary
    from .retrieval import build_vector_index
    from .workflow import (draft_questions, freeze_gold, lock_test, estimate_batch, run_experiment,
                           ALL_METHODS, MAIN_METHODS, re_safe_name)
    from .evaluation import export_blind_review, summarize, plot_results
    if args.command == "status":
        result = readiness(root)
    elif args.command in {"db-init", "db-status"}:
        from .database import initialize, inspect_database
        result = initialize(root) if args.command == "db-init" else inspect_database()
    elif args.command == "local-db":
        from .local_postgres import manage
        result = manage(root, args.action)
    elif args.command == "prepare":
        result = prepare_native(root, config, render=not args.no_render)
        from .database import sync_prepared
        result["database_sync"] = sync_prepared(root)
    elif args.command == "sync-prepared":
        from .database import sync_prepared
        result = sync_prepared(root)
    elif args.command == "tokenizers":
        result = {model: TokenCounter(model, root / "data/tokenizers").fingerprint
                  for model in (config.embedding_model, config.answer_model)}
    elif args.command == "freeze-corpus":
        result = freeze_corpus(root, config, TokenCounter(config.embedding_model, root / "data/tokenizers"))
    elif args.command == "freeze-gold":
        result = freeze_gold(root, config)
    elif args.command == "lock-test":
        result = lock_test(root, config)
    elif args.command == "estimate":
        result = estimate_batch(config, args.questions, ALL_METHODS if args.ablation else MAIN_METHODS)
    elif args.command in {"vision", "glossary", "draft-gold", "embed"}:
        if not re_safe_name(args.batch):
            raise ValueError("Invalid batch ID")
        namespace = read_json(root / "data/prepared/manifest.json")["source_hash"] if args.command == "vision" else read_json(root / "data/corpus.json")["corpus_hash"]
        client = OpenRouter(root, config, args.batch, args.command, namespace)
        if args.command == "vision":
            result = vision_extract(root, client, args.limit)
        elif args.command == "glossary":
            result = {"draft_terms": draft_glossary(root, client)}
        elif args.command == "draft-gold":
            result = draft_questions(root, client, config, limit_batches=args.limit)
        else:
            result = build_vector_index(root, client, config)
    elif args.command == "run":
        result = str(run_experiment(root, config, run_id=args.run_id, batch_id=args.batch,
                    split=args.split, limit=args.limit, methods=ALL_METHODS if args.ablation else MAIN_METHODS))
    elif args.command in {"blind-review", "report"}:
        if not re_safe_name(args.run_id):
            raise ValueError("Invalid run ID")
        directory = root / "outputs/runs" / args.run_id
        if args.command == "blind-review":
            result = str(export_blind_review(directory, config.seed))
        else:
            frame, summary, ci, winner = summarize(directory, require_human=not args.preliminary, seed=config.seed)
            result = {"summary": summary.to_dict(orient="records"), "comparisons": ci,
                      "recommendation": winner, "plot": str(plot_results(directory, frame, summary))}
    else:
        from .database import open_store
        result = open_store(root).ledger(args.batch)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
