import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision.transforms import functional as TF
from transformers import SegformerForSemanticSegmentation


def load_model(pth_path: str, device: str = "cpu"):
    """Load segformer_flask.pth once at app startup."""
    checkpoint = torch.load(pth_path, map_location=device, weights_only=False)

    cfg = checkpoint["model_config"]
    model = SegformerForSemanticSegmentation.from_pretrained(
        cfg["base"],
        num_labels=cfg["num_labels"],
        ignore_mismatched_sizes=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.to(device)

    return model, cfg, checkpoint["preprocessing"]


def preprocess(image: Image.Image, image_size: int, mean: list, std: list) -> torch.Tensor:
    """Resize, normalise, and batch an image for the model."""
    img = image.convert("RGB")
    img = TF.resize(img, (image_size, image_size))
    img = TF.to_tensor(img)
    img = TF.normalize(img, mean=mean, std=std)
    return img.unsqueeze(0)  # (1, 3, H, W)


def predict(model, tensor: torch.Tensor, cfg: dict, device: str = "cpu"):
    """Run inference and return a binary mask (uint8) and probability map (float32)."""
    tensor = tensor.to(device)

    with torch.no_grad():
        logits = model(pixel_values=tensor).logits          # (1, 1, H/4, W/4)
        logits = F.interpolate(
            logits,
            size=(cfg["image_size"], cfg["image_size"]),
            mode="bilinear",
            align_corners=False,
        )                                                    # (1, 1, H, W)

    prob = torch.sigmoid(logits[0, 0]).cpu().numpy()         # (H, W) float32
    mask = (prob > cfg["threshold"]).astype(np.uint8) * 255  # (H, W) uint8
    return mask, prob