"""CER/WER use edit distance; BLEU/chrF use sacreBLEU for reproducibility."""
from Levenshtein import distance
from sacrebleu.metrics import BLEU, CHRF


def error_rate(reference: str, hypothesis: str, words: bool = False) -> float:
    ref = reference.split() if words else list(reference)
    hyp = hypothesis.split() if words else list(hypothesis)
    return distance(ref, hyp) / max(1, len(ref))


def score(reference_kn: str, predicted_kn: str, reference_en: str, predicted_en: str) -> dict:
    return {
        "cer": error_rate(reference_kn, predicted_kn),
        "wer": error_rate(reference_kn, predicted_kn, words=True),
        "bleu": BLEU().sentence_score(predicted_en, [reference_en]).score,
        "chrf": CHRF().sentence_score(predicted_en, [reference_en]).score,
    }
