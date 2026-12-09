import json

import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def test_model(
    model,
    test_dataloader,
    loss_function,
    device,
    save_path,
    output_type="log_probs",
):
    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for data, target in test_dataloader:
            data = data.to(device, dtype=torch.float32)
            target = target.to(device, dtype=torch.long).reshape(-1)

            output = model(data)
            loss = loss_function(output, target)

            if output_type == "log_probs":
                probabilities = output.exp()
            elif output_type == "logits":
                probabilities = torch.softmax(output, dim=1)
            else:
                raise ValueError("output_type must be 'log_probs' or 'logits'")

            predictions = probabilities.argmax(dim=1)

            total_loss += loss.item() * data.size(0)
            total_samples += data.size(0)

            all_labels.extend(target.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())
            all_probabilities.extend(probabilities.cpu().tolist())

    if total_samples == 0:
        raise ValueError("The test DataLoader is empty.")

    num_classes = len(all_probabilities[0])
    class_indices = list(range(num_classes))

    metrics = {
        "test_loss": total_loss / total_samples,
        "accuracy": accuracy_score(all_labels, all_predictions),
        "balanced_accuracy": balanced_accuracy_score(
            all_labels, all_predictions
        ),
        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            labels=class_indices,
            average="macro",
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            all_labels,
            all_predictions,
            labels=class_indices,
        ).tolist(),
        "classification_report": classification_report(
            all_labels,
            all_predictions,
            labels=class_indices,
            output_dict=True,
            zero_division=0,
        ),
    }

    # Binary ROC-AUC requires both classes to appear in the test set.
    if num_classes == 2 and len(set(all_labels)) == 2:
        positive_class_probabilities = [
            probabilities[1] for probabilities in all_probabilities
        ]
        metrics["roc_auc"] = roc_auc_score(
            all_labels, positive_class_probabilities
        )

    results = {
        "metrics": metrics,
        "labels": all_labels,
        "predictions": all_predictions,
        "probabilities": all_probabilities,
    }

    with open(save_path, "w") as file:
        json.dump(results, file, indent=2)

    return metrics