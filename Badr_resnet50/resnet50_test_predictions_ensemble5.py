
# BADR

resnet_model.eval()

test_predictions = []
test_probabilities = []
test_image_ids = []

with torch.no_grad():

    for images, image_ids in resnet_test_loader:

        images = images.to(DEVICE)

        outputs = resnet_model(images)

        probabilities = torch.softmax(outputs, dim=1)
        predictions = torch.argmax(outputs, dim=1)

        test_predictions.extend(predictions.cpu().numpy())
        test_probabilities.extend(probabilities.cpu().numpy())
        test_image_ids.extend(image_ids)

test_predictions = np.array(test_predictions)
test_probabilities = np.array(test_probabilities)
test_image_ids = np.array(test_image_ids)

test_predicted_classes = [
    INDEX_TO_CLASS[int(pred)]
    for pred in test_predictions
]

print("Total Test Predictions:", len(test_predictions))
print("Predictions Shape:", test_predictions.shape)
print("Probabilities Shape:", test_probabilities.shape)

print("\nFirst 20 Predicted Classes:")
print(test_predicted_classes[:20])

# Save Ensemble Outputs
np.savez(
    "/kaggle/working/resnet50_ensemble_outputs.npz",
    probabilities=test_probabilities,
    image_ids=test_image_ids,
    class_names=np.array(CLASS_NAMES)
)

# Save Final Model
torch.save(
    resnet_model.state_dict(),
    "/kaggle/working/resnet50_final.pth"
)

print("\nEnsemble Outputs Saved Successfully!")
print("Final Model Saved Successfully!")
