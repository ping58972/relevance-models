"""Inspect expansion terms and compare ranked lists for maintenance search."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from feedback import LanguageModels
from media import bar_chart, publish


def ndcg(order, relevant, k=5):
    gains = sum(1 / math.log2(rank + 1) for rank, key in enumerate(order[:k], 1)
                if key in relevant)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return gains / ideal if ideal else 0.0


def analyze(model, query, relevant=()):
    original, rm1, rm3, feedback = model.expand(query)
    distributions = {"Query likelihood": original, "RM1": rm1, "RM3": rm3}
    orders = {name: model.rank(weights)[:5] for name, weights in distributions.items()}
    return {"query": query, "relevant": list(relevant), "feedback": feedback,
            "models": distributions, "rankings": orders,
            "ndcg_at_5": {name: ndcg(order, relevant) for name, order in orders.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    fixture = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
    model = LanguageModels(fixture["documents"])
    if args.query is not None:
        print(json.dumps(analyze(model, args.query), indent=2))
        return
    rows = [analyze(model, case["text"], case["relevant"]) for case in fixture["queries"]]
    scores = {name: mean(row["ndcg_at_5"][name] for row in rows) for name in rows[0]["rankings"]}
    publish(
        {"summary": {"queries": len(rows), "documents": len(fixture["documents"]),
                     "mean_ndcg_at_5": scores}, "per_query": rows},
        "Relevance models",
        [("First-pass search", "Rank maintenance records with a smoothed query language model."),
         ("Estimate RM1", "Mix the top document models using normalized likelihood weights."),
         ("Interpolate RM3", "Keep some original-query weight and inspect the reranking.")],
        "Pseudo-relevance feedback on maintenance search",
        lambda ax: bar_chart(ax, scores, xlabel="Mean nDCG@5", maximum=1),
        "Feedback can expose useful vocabulary or drift away from a short query. The JSON records the terms and ranking for every case.",
        make_video=args.video,
    )


if __name__ == "__main__":
    main()
