import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os, time, copy

# ---------------- DATA ----------------
def load_data(data_dir, batch_size=32):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    
    # ✅ Debug fix: make sure dataset path exists
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Dataset path not found: {data_dir}")
    
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    
    if len(dataset) == 0:
        raise ValueError("Dataset folder is empty or incorrectly structured. "
                         "Make sure it contains subfolders like NORMAL/, PNEUMONIA/, TUBERCULOSIS/")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, dataset.classes

# ---------------- MODEL ----------------
def create_densenet(num_classes):
    try:
        # ✅ Correct weight enum name for torchvision >=0.15
        weights = models.DenseNet121_Weights.IMAGENET1K_V1
        model = models.densenet121(weights=weights)
    except AttributeError:
        # ✅ Fallback for older torchvision
        model = models.densenet121(pretrained=True)

    # Freeze base layers
    for p in model.parameters():
        p.requires_grad = False

    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, num_classes)
    )
    return model

# ---------------- TRAINING ----------------
def train_model(model, criterion, optimizer, train_loader, val_loader, device, num_epochs=10):
    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(num_epochs):
        print(f"\nEpoch [{epoch + 1}/{num_epochs}]")
        for phase in ["train", "val"]:
            model.train() if phase == "train" else model.eval()
            loader = train_loader if phase == "train" else val_loader
            running_loss, corrects = 0.0, 0

            for inputs, labels in loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs, 1)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                corrects += torch.sum(preds == labels).item()

            epoch_acc = corrects / len(loader.dataset)
            print(f"{phase.capitalize()} Accuracy: {epoch_acc:.4f}")

            # Save best weights
            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_weights = copy.deepcopy(model.state_dict())
                torch.save(best_weights, os.path.join("models", "densenet_model.pth"))
                print("Best model saved!")

    model.load_state_dict(best_weights)
    print(f"\nTraining complete. Best Accuracy: {best_acc:.4f}")
    return model

# ---------------- MAIN ----------------
def main():
    data_path = r"C:\My Work\DL\final\xray"  # ✅ Update your dataset path
    os.makedirs("models", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")
    train_loader, val_loader, classes = load_data(data_path)
    print(f"Classes found: {classes}")

    model = create_densenet(len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=0.0003)

    train_model(model, criterion, optimizer, train_loader, val_loader, device, num_epochs=10)

if __name__ == "__main__":
    main()
