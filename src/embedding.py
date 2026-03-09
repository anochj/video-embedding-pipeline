import open_clip
import torch
from PIL import Image
from typing import Any

MODEL_NAME = "ViT-B-16"
PRETRAINED = "laion2b_s34b_b88k"

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

model: Any
preprocess: Any
model, preprocess, _ = open_clip.create_model_and_transforms(
    MODEL_NAME,
    pretrained=PRETRAINED,
    cache_dir="./model_cache/open_clip"
)
tokenizer: Any = open_clip.get_tokenizer(MODEL_NAME)
model = model.to(device)
model.eval()

CLIP_EMBEDDING_DIM = model.text_projection.shape[1]

def embed_text(text: str) -> torch.Tensor:
    tokens = tokenizer([text]).to(device)
    with torch.inference_mode():
        text_features = model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features.cpu()


def embed_image(image: Image.Image) -> torch.Tensor:
    image_input = preprocess(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        image_features = model.encode_image(image_input)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    return image_features.cpu()


def embed_images(images: list[Image.Image]) -> torch.Tensor:
    if not images:
        raise ValueError("images must not be empty")

    batch = torch.stack([preprocess(image) for image in images]).to(device)

    with torch.inference_mode():
        feats = model.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)

    return feats.cpu()