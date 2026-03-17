import argparse
import json
import torch
from PIL import Image
from torchvision import transforms

from transformers import ViTImageProcessor, ViTForImageClassification


def get_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def predict(model, processor, image_path, device, top_k=5):
    image = Image.open(image_path).convert("RGB")

    inputs = processor(images=image, return_tensors="pt").to(device)
    outputs = model(**inputs)

    logits = outputs.logits
    probs = torch.softmax(logits, dim=1)[0]

    top_probs, top_indices = probs.topk(top_k)

    results = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        label = model.config.id2label[idx]
        results.append({"label": label, "probability": round(prob, 4)})

    return results


def main(args):
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model_name = "google/vit-base-patch16-224"

    processor = ViTImageProcessor.from_pretrained(model_name)
    model = ViTForImageClassification.from_pretrained(model_name).to(device)
    model.eval()

    results = predict(model, processor, args.image, device, top_k=args.top_k)

    print(f"\nTop-{args.top_k} predictions for: {args.image}")
    for rank, item in enumerate(results, 1):
        print(f"  {rank}. {item['label']:30s} {item['probability']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ViT inference on a single image")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()
    main(args)
