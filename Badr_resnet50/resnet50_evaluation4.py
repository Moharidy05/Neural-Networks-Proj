
# BADR

checkpoint = torch.load(
    "/kaggle/working/resnet50_finetuned_best.pth",
    map_location=DEVICE
)

resnet_model.load_state_dict(checkpoint["model_state_dict"])
resnet_model.eval()

print("ResNet50 loaded successfully!")
print("Best Epoch:", checkpoint["epoch"])
print("Best Validation Accuracy:", checkpoint["val_accuracy"])

# Validation Predictions
y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in resnet_val_loader:

        images = images.to(DEVICE)

        outputs = resnet_model(images)
        predictions = torch.argmax(outputs, dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predictions.cpu().numpy())

# Evaluation
accuracy = accuracy_score(y_true, y_pred)

print("\nValidation Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))
