"""Translation quality metrics: BLEU and chrF.

Implemented here rather than pulled in as a dependency -- they are short,
and seeing the arithmetic is half the point of a from-scratch project.
Both accept multiple reference translations per sentence, which matters for
this corpus: many English sentences have several valid Hindi renderings.
"""

import math
from collections import Counter


def ngram_counts(tokens, n):
    """Count all n-grams in a token list."""
    return Counter(
        tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)
    )


def corpus_bleu(hypotheses, references, max_n=4):
    """
    Corpus-level BLEU.

    Args:
        hypotheses: list of predicted strings
        references: list of lists of reference strings (one list per hypothesis)
        max_n: highest n-gram order (BLEU-4 by default)

    Returns:
        dict with the score (0-100), per-order precisions, and brevity penalty.
    """
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must be the same length")

    matches = [0] * max_n
    totals = [0] * max_n
    hyp_len, ref_len = 0, 0

    for hyp, refs in zip(hypotheses, references):
        hyp_tokens = hyp.split()
        ref_token_lists = [ref.split() for ref in refs]

        hyp_len += len(hyp_tokens)
        # Against the reference length closest to this hypothesis
        ref_len += min(
            (abs(len(r) - len(hyp_tokens)), len(r)) for r in ref_token_lists
        )[1]

        for n in range(1, max_n + 1):
            hyp_counts = ngram_counts(hyp_tokens, n)
            if not hyp_counts:
                continue

            # Clip each n-gram by the best count across references
            max_ref = Counter()
            for ref_tokens in ref_token_lists:
                for gram, count in ngram_counts(ref_tokens, n).items():
                    max_ref[gram] = max(max_ref[gram], count)

            matches[n - 1] += sum(
                min(count, max_ref[gram]) for gram, count in hyp_counts.items()
            )
            totals[n - 1] += sum(hyp_counts.values())

    # Orders with no n-grams at all (sentences shorter than n) are skipped
    # rather than scored as zero, which would sink the whole corpus score.
    # Smoothing keeps one missing n-gram from zeroing an order outright.
    precisions = []
    log_sum, used = 0.0, 0

    for m, t in zip(matches, totals):
        if t == 0:
            precisions.append(None)
            continue

        p = (m / t) if m > 0 else 1.0 / (2 * t)
        precisions.append(p)
        log_sum += math.log(p)
        used += 1

    reported = [100 * p if p is not None else 0.0 for p in precisions]

    if used == 0:
        return {
            "bleu": 0.0,
            "precisions": reported,
            "brevity_penalty": 0.0,
            "hyp_len": hyp_len,
            "ref_len": ref_len,
        }

    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(1, hyp_len))

    return {
        "bleu": 100 * bp * math.exp(log_sum / used),
        "precisions": reported,
        "brevity_penalty": bp,
        "hyp_len": hyp_len,
        "ref_len": ref_len,
    }


def _char_ngrams(text, n):
    """Character n-grams, with whitespace collapsed out."""
    chars = "".join(text.split())
    return Counter(chars[i:i + n] for i in range(len(chars) - n + 1))


def chrf(hypotheses, references, max_n=6, beta=2.0):
    """
    Corpus-level chrF: an F-score over character n-grams.

    Word-level BLEU is harsh on Hindi, where inflections attach to the stem
    and a single wrong suffix destroys a whole word match. Character n-grams
    give partial credit for getting most of a word right, so chrF tracks
    translation quality better on morphologically rich languages.

    beta weights recall this many times more than precision.
    """
    total_precision, total_recall = 0.0, 0.0

    for hyp, refs in zip(hypotheses, references):
        # Score against the best-matching reference
        best = 0.0
        best_pair = (0.0, 0.0)

        for ref in refs:
            precisions, recalls = [], []

            for n in range(1, max_n + 1):
                hyp_grams = _char_ngrams(hyp, n)
                ref_grams = _char_ngrams(ref, n)

                overlap = sum(
                    min(count, ref_grams[gram])
                    for gram, count in hyp_grams.items()
                )
                hyp_total = sum(hyp_grams.values())
                ref_total = sum(ref_grams.values())

                precisions.append(overlap / hyp_total if hyp_total else 0.0)
                recalls.append(overlap / ref_total if ref_total else 0.0)

            precision = sum(precisions) / max_n
            recall = sum(recalls) / max_n

            beta_sq = beta ** 2
            denominator = beta_sq * precision + recall
            score = (
                (1 + beta_sq) * precision * recall / denominator
                if denominator > 0 else 0.0
            )

            if score >= best:
                best = score
                best_pair = (precision, recall)

        total_precision += best_pair[0]
        total_recall += best_pair[1]

    n_sentences = max(1, len(hypotheses))
    precision = total_precision / n_sentences
    recall = total_recall / n_sentences

    beta_sq = beta ** 2
    denominator = beta_sq * precision + recall
    score = (
        (1 + beta_sq) * precision * recall / denominator
        if denominator > 0 else 0.0
    )

    return {
        "chrf": 100 * score,
        "precision": 100 * precision,
        "recall": 100 * recall,
    }
