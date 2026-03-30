"""
scripts/evaluate.py

Runs full evaluation of the summarizer on the test split.
Outputs metrics CSV and a printed summary.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --n 100 --output data/my_eval.csv
"""

import sys
import json
import argparse
from pathlib import Path

import yaml
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ner.medical_ner import MedicalNER
from src.rag.retriever import MedicalRAGRetriever
from src.summarizer.model import MedEaseSummarizer
from src.evaluation.metrics import MedEaseEvaluator


def main(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    processed_dir = Path(cfg["paths"]["data_processed"])
    model_dir = Path(cfg["training"]["output_dir"])

    test_path = processed_dir / "test.json"
    if not test_path.exists():
        logger.error(f"Test data not found at {test_path}. Run: python scripts/download_datasets.py")
        sys.exit(1)

    with open(test_path) as f:
        test_data = json.load(f)

    logger.info(f"Test set: {len(test_data)} samples | evaluating on {args.n}")

    # ------------------------------------------------------------------
    # Initialise pipeline
    # ------------------------------------------------------------------
    logger.info("Initialising NER...")
    ner = MedicalNER(
        primary_model=cfg["ner"]["spacy_model"],
        fallback_model=cfg["ner"]["spacy_fallback"],
    )

    logger.info("Initialising RAG retriever...")
    rag = MedicalRAGRetriever(
        embedding_model=cfg["rag"]["embedding_model"],
        persist_dir=cfg["rag"]["chroma_persist_dir"],
    )

    custom_model = str(model_dir) if model_dir.exists() else None
    if custom_model:
        logger.info(f"Using fine-tuned model: {custom_model}")
    else:
        logger.info("Fine-tuned model not found. Using base Flan-T5.")

    summarizer = MedEaseSummarizer(
        custom_model_path=custom_model,
        use_rag=True,
        num_beams=cfg["summarizer"]["num_beams"],
        length_penalty=cfg["summarizer"]["length_penalty"],
    )

    evaluator = MedEaseEvaluator(
        bertscore_model=cfg["evaluation"]["bertscore_model"],
        lang=cfg["evaluation"]["bertscore_lang"],
    )

    # ------------------------------------------------------------------
    # Build callables for evaluator
    # ------------------------------------------------------------------
    def summarize_fn(text: str) -> str:
        analysis = ner.analyse(text)
        result = summarizer.summarize(
            text,
            report_scale=analysis.report_scale,
            rag_retriever=rag,
            abnormal_labs=analysis.abnormal_labs,
        )
        return result["structured"]

    texts = [d["text"] for d in test_data]
    references = [d["summary"] for d in test_data]

    # ------------------------------------------------------------------
    # Run evaluation
    # ------------------------------------------------------------------
    logger.info("Running evaluation...")
    df = evaluator.evaluate_batch(
        summarize_fn=summarize_fn,
        texts=texts,
        references=references,
        analyse_fn=ner.analyse,
        n=args.n,
    )

    evaluator.print_report(df)
    csv_path, json_path = evaluator.save_report(df, output_path=args.output)
    print(f"\nResults saved to: {csv_path}")
    print(f"Summary JSON:     {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MedEase summarizer")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--n", type=int, default=50, help="Number of test samples to evaluate")
    parser.add_argument("--output", default="data/evaluation_report.csv")
    args = parser.parse_args()
    main(args)
