"""
src/evaluation/metrics.py

Evaluation framework: ROUGE, BERTScore, and clinical entity coverage.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Callable
import pandas as pd
from loguru import logger


class MedEaseEvaluator:
    """
    Computes ROUGE, BERTScore, and clinical entity coverage
    for a batch of (hypothesis, reference) pairs.
    """

    def __init__(self, bertscore_model: str = "distilbert-base-uncased", lang: str = "en"):
        self.bertscore_model = bertscore_model
        self.lang = lang
        self._rouge_scorer = None

    def _get_rouge(self):
        if self._rouge_scorer is None:
            from rouge_score import rouge_scorer
            self._rouge_scorer = rouge_scorer.RougeScorer(
                ["rouge1", "rouge2", "rougeL"], use_stemmer=True
            )
        return self._rouge_scorer

    # ------------------------------------------------------------------
    # Individual metrics
    # ------------------------------------------------------------------

    def rouge(self, hypothesis: str, reference: str) -> dict[str, float]:
        scorer = self._get_rouge()
        scores = scorer.score(reference, hypothesis)
        return {
            "rouge1_p": scores["rouge1"].precision,
            "rouge1_r": scores["rouge1"].recall,
            "rouge1_f": scores["rouge1"].fmeasure,
            "rouge2_f": scores["rouge2"].fmeasure,
            "rougeL_f": scores["rougeL"].fmeasure,
        }

    def bertscore_batch(self, hypotheses: list[str], references: list[str]) -> dict[str, float]:
        try:
            import bert_score
            P, R, F = bert_score.score(
                hypotheses, references,
                lang=self.lang,
                model_type=self.bertscore_model,
                verbose=False,
            )
            return {
                "bertscore_P": float(P.mean()),
                "bertscore_R": float(R.mean()),
                "bertscore_F": float(F.mean()),
            }
        except Exception as exc:
            logger.warning(f"BERTScore failed: {exc}")
            return {"bertscore_P": 0.0, "bertscore_R": 0.0, "bertscore_F": 0.0}

    def clinical_coverage(self, hypothesis: str, entities: dict) -> dict:
        """Fraction of extracted clinical entities mentioned in the summary."""
        hyp_lower = hypothesis.lower()
        all_ents: list[str] = []
        for items in entities.values():
            if isinstance(items, list):
                all_ents.extend(items)
        if not all_ents:
            return {"coverage": 0.0, "n_entities": 0, "n_covered": 0}
        covered = sum(1 for e in all_ents if e.lower() in hyp_lower)
        return {
            "coverage": covered / len(all_ents),
            "n_entities": len(all_ents),
            "n_covered": covered,
        }

    # ------------------------------------------------------------------
    # Batch evaluation
    # ------------------------------------------------------------------

    def evaluate_batch(
        self,
        summarize_fn: Callable[[str], str],
        texts: list[str],
        references: list[str] | None = None,
        analyse_fn: Callable | None = None,
        n: int = 50,
    ) -> pd.DataFrame:
        """
        Evaluate a summarizer over n samples.

        Parameters
        ----------
        summarize_fn : callable(text) -> summary string
        texts : list of input texts
        references : list of reference summaries (or None for pseudo-reference)
        analyse_fn : callable(text) -> ClinicalAnalysis (for coverage metric)
        n : how many samples to evaluate
        """
        from tqdm import tqdm
        rows = []
        hyps, refs = [], []

        for i, text in enumerate(tqdm(texts[:n], desc="Evaluating")):
            try:
                summary = summarize_fn(text)
                ref = references[i] if references else text[:300]
                hyps.append(summary)
                refs.append(ref)

                row = self.rouge(summary, ref)
                row["summary_length_words"] = len(summary.split())
                row["summary_length_chars"] = len(summary)

                if analyse_fn is not None:
                    analysis = analyse_fn(text)
                    ents = {}
                    if hasattr(analysis, "entities"):
                        e = analysis.entities
                        ents = {
                            "diseases": e.diseases,
                            "medications": e.medications,
                            "anatomy": e.anatomy,
                        }
                    cov = self.clinical_coverage(summary, ents)
                    row.update(cov)

                rows.append(row)
            except Exception as exc:
                logger.warning(f"Sample {i} failed: {exc}")

        df = pd.DataFrame(rows)

        # BERTScore over the whole batch at once (efficient)
        if hyps:
            bs = self.bertscore_batch(hyps, refs)
            for col, val in bs.items():
                df[col] = val

        return df

    def print_report(self, df: pd.DataFrame):
        """Print a formatted evaluation report."""
        print("\n" + "=" * 60)
        print("MEDEASE EVALUATION REPORT")
        print("=" * 60)
        print(f"Samples evaluated : {len(df)}")
        print()
        metrics = [c for c in df.columns if c not in ("n_entities", "n_covered", "summary_length_words", "summary_length_chars")]
        for m in metrics:
            if m in df.columns:
                print(f"  {m:<30s}: {df[m].mean():.4f}")
        if "summary_length_words" in df.columns:
            print(f"\n  Mean summary length : {df['summary_length_words'].mean():.0f} words")
        print("=" * 60)

    def save_report(self, df: pd.DataFrame, output_path: str = "data/evaluation_report.csv"):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        summary = df.mean(numeric_only=True).to_dict()
        json_path = output_path.replace(".csv", "_summary.json")
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Saved evaluation report: {output_path}")
        return output_path, json_path
