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
    output_type=None,
):
    if output_type is None:
        output_type = getattr(model, "output_type", "log_probs")
    if output_type not in ("log_probs", "logits"):
        raise ValueError("output_type must be 'log_probs' or 'logits'")
    model.eval()

    outputs = []
    targets = []

    with torch.no_grad():
        for data, target in test_dataloader:
            data = data.to(device, dtype=torch.float32)
            outputs.append(model(data))
            targets.append(target.to(device, dtype=torch.long).reshape(-1))

        if not targets:
            raise ValueError("The test DataLoader is empty.")

        output = torch.cat(outputs)
        target = torch.cat(targets)
        test_loss = loss_function(output, target).item()
        probabilities = output.exp() if output_type == "log_probs" else torch.softmax(output, dim=1)

    all_labels = target.cpu().tolist()
    all_predictions = output.argmax(dim=1).cpu().tolist()
    all_probabilities = probabilities.cpu().tolist()

    results = classification_results(all_labels, all_predictions, all_probabilities, test_loss)
    with open(save_path, "w") as file:
        json.dump(results, file, indent=2)
    return results["metrics"]


def classification_results(all_labels, all_predictions, all_probabilities, test_loss):
    num_classes = len(all_probabilities[0])
    class_indices = list(range(num_classes))

    metrics = {
        "test_loss": test_loss,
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

    return {
        "metrics": metrics,
        "labels": all_labels,
        "predictions": all_predictions,
        "probabilities": all_probabilities,
    }
