import argparse
import json
import torch
from PIL import Image
from torchvision import transforms

from model import vit_base_patch16_224


def load_model(checkpoint_path, num_classes, device):
    model = vit_base_patch16_224(num_classes=num_classes)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def get_transform(image_size=224):
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def predict(model, image_path, transform, device, class_names=None, top_k=5):
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0]

    top_probs, top_indices = probs.topk(top_k)

    results = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        label = class_names[idx] if class_names else str(idx)
        results.append({"label": label, "probability": round(prob, 4)})

    return results


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class_names = None
    if args.class_names:
        with open(args.class_names) as f:
            class_names = json.load(f)

    num_classes = len(class_names) if class_names else args.num_classes
    model = load_model(args.checkpoint, num_classes, device)
    transform = get_transform(args.image_size)

    results = predict(model, args.image, transform, device, class_names, top_k=args.top_k)

    print(f"\nTop-{args.top_k} predictions for: {args.image}")
    for rank, item in enumerate(results, 1):
        print(f"  {rank}. {item['label']:30s} {item['probability']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ViT inference on a single image")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pth)")
    parser.add_argument("--num_classes", type=int, default=1000, help="Number of output classes")
    parser.add_argument("--class_names", type=str, default=None, help="Path to JSON file mapping index -> class name")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()
    main(args)
