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

def query_video(
    query: str | None = None,
    images: list[Image.Image] | None = None,
    negative_query: str | None = None,
    top_k: int = 5
):
    positive_embeddings = []
    negative_embeddings = []

    if query:
        query_embedding = embed_text(query)[0].tolist()
        positive_embeddings.append(query_embedding)

    if images:
        image_embeddings = embed_images(images).tolist()
        positive_embeddings.extend(image_embeddings)

    if negative_query:
        negative_embedding = embed_text(negative_query)[0].tolist()
        negative_embeddings.append(negative_embedding)

    if not positive_embeddings:
        raise ValueError("At least one of query or images must be provided")

    result = client.query_points(
        collection_name=SCENE_COLLECTION,
        query=models.RecommendQuery(recommend=models.RecommendInput(
            positive=positive_embeddings,
            negative=negative_embeddings
        )),
        limit=top_k
    )

    # Extract unique video IDs from scene results
    video_ids = list({
        point.payload["video_id"]
        for point in result.points
        if point.payload is not None
    })

    # Fetch video details from videos collection
    videos = client.retrieve(
        collection_name=VIDEO_COLLECTION,
        ids=video_ids
    )

    # Create a map of video_id to video details
    video_map = {video.id: video.payload for video in videos}

    # Map scene results to video details
    results = []
    for point in result.points:
        if point.payload is None:
            continue
        video_id = point.payload["video_id"]
        video_payload = video_map.get(video_id) or {}
        results.append({
            "video_id": video_id,
            "scene_index": point.payload["scene_index"],
            "score": point.score,
            "title": video_payload.get("title"),
            "url": video_payload.get("url"),
        })

    return results