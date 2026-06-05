from pathlib import Path

from src.classifier import NaiveBayesTextClassifier
from src.data_loader import load_dataset
from src.evaluation import accuracy_score


def main():
    rows = load_dataset(Path("data/support_tickets.csv"))
    train_rows, test_rows = make_small_split(rows)

    classifier = NaiveBayesTextClassifier()
    classifier.fit(
        texts=[row["text"] for row in train_rows],
        labels=[row["label"] for row in train_rows],
    )

    predictions = [classifier.predict(row["text"]) for row in test_rows]
    expected = [row["label"] for row in test_rows]

    print("Accuracy:", round(accuracy_score(expected, predictions), 2))
    print()

    examples = [
        "I cannot login to my account after resetting my password",
        "My card was charged twice this month",
        "The app keeps crashing when I upload a file",
    ]

    for message in examples:
        print(message)
        print("Prediction:", classifier.predict(message))
        print()

def make_small_split(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["label"], []).append(row)

    train_rows = []
    test_rows = []

    for label_rows in grouped.values():
        train_rows.extend(label_rows[:-1])
        test_rows.append(label_rows[-1])

    return train_rows, test_rows


if __name__ == "__main__":
    main()
