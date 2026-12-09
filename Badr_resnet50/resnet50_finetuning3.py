
# BADR

# Load Best Feature Extraction Model
checkpoint = torch.load(
    "/kaggle/working/resnet50_best.pth",
    map_location=DEVICE
)

resnet_model.load_state_dict(checkpoint["model_state_dict"])

# Freeze All Layers
for param in resnet_model.parameters():
    param.requires_grad = False

# Unfreeze Layer 4
for param in resnet_model.layer4.parameters():
    param.requires_grad = True

# Keep FC Trainable
for param in resnet_model.fc.parameters():
    param.requires_grad = True

# Optimizer with Different Learning Rates
optimizer = optim.AdamW([
    {
        "params": resnet_model.layer4.parameters(),
        "lr": 0.0001
    },
    {
        "params": resnet_model.fc.parameters(),
        "lr": 0.0005
    }
], weight_decay=1e-4)

criterion = nn.CrossEntropyLoss()

EPOCHS = 10
best_val_accuracy = 0.0

for epoch in range(EPOCHS):

    resnet_model.train()
    total_loss = 0

    for images, labels in resnet_train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = resnet_model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Validation
    resnet_model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in resnet_val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = resnet_model(images)
            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    val_accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Loss: {total_loss/len(resnet_train_loader):.4f} "
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save({
            "model_state_dict": resnet_model.state_dict(),
            "class_names": CLASS_NAMES,
            "val_accuracy": best_val_accuracy,
            "epoch": epoch + 1
        }, "/kaggle/working/resnet50_finetuned_best.pth")

print("\nFine-Tuning Finished!")
print("Best Validation Accuracy:", best_val_accuracy)
