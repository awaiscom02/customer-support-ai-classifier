import csv


def load_dataset(path):
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))

