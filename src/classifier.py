import math
from collections import Counter, defaultdict

from src.text_utils import tokenize


class NaiveBayesTextClassifier:
    def __init__(self):
        self.labels = []
        self.label_counts = Counter()
        self.word_counts = defaultdict(Counter)
        self.total_words = Counter()
        self.vocabulary = set()

    def fit(self, texts, labels):
        self.labels = sorted(set(labels))

        for text, label in zip(texts, labels):
            self.label_counts[label] += 1
            words = tokenize(text)

            for word in words:
                self.word_counts[label][word] += 1
                self.total_words[label] += 1
                self.vocabulary.add(word)

    def predict(self, text):
        words = tokenize(text)
        scores = {}

        for label in self.labels:
            scores[label] = self._score_label(label, words)

        return max(scores, key=scores.get)

    def _score_label(self, label, words):
        total_docs = sum(self.label_counts.values())
        label_prior = self.label_counts[label] / total_docs
        score = math.log(label_prior)

        vocabulary_size = len(self.vocabulary)

        for word in words:
            word_count = self.word_counts[label][word]
            probability = (word_count + 1) / (self.total_words[label] + vocabulary_size)
            score += math.log(probability)

        return score

