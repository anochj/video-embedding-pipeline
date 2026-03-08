from pathlib import Path
import uuid
from PIL import Image
from qdrant_client import models
from src.frame_extraction import extract_scene_frames
from src.embedding import embed_images, embed_text
from src.qdrant import client, VIDEO_COLLECTION, SCENE_COLLECTION

def embed_video(file_path: str, title: str, url: str):
    video_path = Path(file_path)

    frames = extract_scene_frames(str(video_path))
    images = [Image.fromarray(frame) for frame in frames]

    scene_embeddings = embed_images(images).tolist()
    title_embedding = embed_text(title)[0].tolist()

    return scene_embeddings, title_embedding

def index_video(file_path: str, title: str, url: str):
    scene_embeddings, title_embedding = embed_video(file_path, title, url)

    video_id = str(uuid.uuid4())

    client.upsert(
        collection_name=VIDEO_COLLECTION,
        points=[
            models.PointStruct(
                id=video_id,
                payload={
                    "title": title,
                    "url": url,
                },
                vector=title_embedding,
            ),
        ],
    )

    points = [
        models.PointStruct(
            id=str(uuid.uuid4()),
            payload={
                "video_id": video_id,
                "scene_index": i,
            },
            vector=embed,
        )
        for i, embed in enumerate(scene_embeddings)
    ]

    client.upsert(
        collection_name=SCENE_COLLECTION,
        points=points
    )