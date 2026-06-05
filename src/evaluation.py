def accuracy_score(expected, predicted):
    if not expected:
        return 0

    correct = 0
    for real_label, predicted_label in zip(expected, predicted):
        if real_label == predicted_label:
            correct += 1

    return correct / len(expected)

