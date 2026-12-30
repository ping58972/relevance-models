"""Weighted query likelihood and RM1/RM3 pseudo-relevance feedback."""
import math
import re
from collections import Counter


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.casefold())


def normalize(weights):
    total = sum(weights.values())
    return {term: count / total for term, count in weights.items()} if total else {}


class LanguageModels:
    def __init__(self, records, mu=15):
        if mu <= 0:
            raise ValueError("mu must be positive")
        self.mu = mu
        self.counts = {key: Counter(tokens(text)) for key, text in records.items()}
        collection = Counter()
        for counts in self.counts.values():
            collection.update(counts)
        self.background = normalize(collection)
        self.lengths = {key: counts.total() for key, counts in self.counts.items()}

    def probability(self, key, term):
        return (self.counts[key][term] + self.mu * self.background.get(term, 0)) / (
            self.lengths[key] + self.mu
        )

    def query_model(self, query):
        return normalize(Counter(term for term in tokens(query) if term in self.background))

    def rank(self, query_model):
        if not query_model:
            return []
        scores = {
            key: sum(weight * math.log(self.probability(key, term))
                     for term, weight in query_model.items() if term in self.background)
            for key in self.counts
        }
        return sorted(scores, key=lambda key: (-scores[key], key))

    def expand(self, query, *, feedback_docs=2, expansion_terms=5, original_weight=0.45):
        if feedback_docs < 1 or expansion_terms < 1 or not 0 <= original_weight <= 1:
            raise ValueError("Invalid feedback settings")
        original = self.query_model(query)
        feedback = self.rank(original)[:feedback_docs]
        if not feedback:
            return original, {}, {}, []
        log_weights = {
            key: sum(weight * math.log(self.probability(key, term)) for term, weight in original.items())
            for key in feedback
        }
        peak = max(log_weights.values())
        posterior = normalize({key: math.exp(score - peak) for key, score in log_weights.items()})
        vocabulary = set().union(*(self.counts[key] for key in feedback))
        mixture = {term: sum(posterior[key] * self.probability(key, term) for key in feedback)
                   for term in vocabulary}
        selected = sorted(mixture, key=lambda term: (-mixture[term], term))[:expansion_terms]
        rm1 = normalize({term: mixture[term] for term in selected})
        rm3 = {term: original_weight * original.get(term, 0)
               + (1 - original_weight) * rm1.get(term, 0) for term in sorted(original.keys() | rm1.keys())}
        return original, rm1, {term: weight for term, weight in rm3.items() if weight > 0}, feedback
