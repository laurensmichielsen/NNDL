from copy import deepcopy

import torch


def train_model(
    model,
    train_dataloader,
    val_dataloader,
    epochs,
    optimizer,
    loss_function,
    device,
    patience,
    min_delta=0.001,
    save_path="best_model.pt",
    epoch_callback=None,
):
    best_loss = float("inf")
    best_weights = None
    counter = 0

    for epoch in range(epochs):
        train_one_epoch(model, train_dataloader, optimizer, loss_function, device)
        print(f"Training epoch {epoch + 1}")
        current_loss = validate(model, val_dataloader, loss_function, device)
        print(f"Validation loss {current_loss}")
        if epoch_callback is not None:
            epoch_callback(epoch + 1, current_loss)

        if current_loss < best_loss - min_delta:
            best_loss = current_loss
            best_weights = deepcopy(model.state_dict())
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)
        torch.save(best_weights, save_path)
        print(f"Best model weights saved to {save_path}")


def train_one_epoch(model, train_dataloader, optimizer, loss_function, device):
    model.train()

    for batch_idx, (data, target) in enumerate(train_dataloader):
        data = data.to(device, dtype=torch.float32)
        target = target.to(device, dtype=torch.long).reshape(-1)

        prediction = model(data)
        loss = loss_function(prediction, target)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()


def validate(model, val_dataloader, loss_function, device):
    model.eval()
    outputs = []
    targets = []

    with torch.no_grad():
        for data, target in val_dataloader:
            data = data.to(device, dtype=torch.float32)
            outputs.append(model(data))
            targets.append(target.to(device, dtype=torch.long).reshape(-1))

        if not targets:
            raise ValueError("The validation DataLoader is empty.")

        # Reduce once so class weights and sum reduction apply to the whole split.
        return loss_function(torch.cat(outputs), torch.cat(targets)).item()

