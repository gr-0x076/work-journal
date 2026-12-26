import os
import torch
import pandas as pd
from PIL import Image
from src.model import get_model
from src.dataset import val_transform  # reuse val_transform!

def predict():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(num_classes=5, pretrained=False)
    model = model.to(device)
    model.load_state_dict(torch.load("models/checkpoints/best_model.pth", map_location=device, weights_only=True))
    model.eval()

    test_dir = "data/raw/test_images"
    results = []

    with torch.no_grad():
        for img_name in sorted(os.listdir(test_dir)):
            # 1. Open image
            img = Image.open(os.path.join(test_dir, img_name)).convert('RGB')
            # 2. Transform
            img = val_transform(img)
            # 3. Predict
            img = img.unsqueeze(0).to(device)
            output = model(img)
            prediction = torch.argmax(output, dim=1).cpu().item()
            # 4. Append to results
            results.append({"image_id": img_name, "label": prediction})

    # Save
    pd.DataFrame(results, columns=["image_id", "label"]).to_csv("submission.csv", index=False)

if __name__ == "__main__":
    predict()