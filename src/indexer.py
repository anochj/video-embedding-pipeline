from pathlib import Path
import uuid
from PIL import Image
from qdrant_client import models
from src.frame_extraction import extract_scene_frames
from src.embedding import embed_images, embed_text
from src.qdrant import client, VIDEO_COLLECTION, SCENE_COLLECTION

SCENE_WEIGHT = 0.75
TITLE_WEIGHT = 0.25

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

def _normalize_results(points):
    if not points:
        return {}

    scores = [p.score for p in points if p.score is not None]
    if not scores:
        return {}

    min_score = min(scores)
    max_score = max(scores)

    if max_score == min_score:
        return {
            str(point.id): 1.0
            for point in points
        }

    return {
        str(point.id): (point.score - min_score) / (max_score - min_score)
        for point in points
    }

def query_video(
    query: str | None = None,
    images: list[Image.Image] | None = None,
    negative_query: str | None = None,
    top_k: int = 5,
    scene_k: int = 20,
    video_k: int = 20,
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

    recommend_query = models.RecommendQuery(
        recommend=models.RecommendInput(
            positive=positive_embeddings,
            negative=negative_embeddings,
        )
    )

    scene_result = client.query_points(
        collection_name=SCENE_COLLECTION,
        query=recommend_query,
        limit=scene_k,
        with_payload=True,
    )

    video_result = client.query_points(
        collection_name=VIDEO_COLLECTION,
        query=recommend_query,
        limit=video_k,
        with_payload=True,
    )

    scene_score_map = _normalize_results(scene_result.points)
    video_score_map = _normalize_results(video_result.points)

    video_payload_map = {}
    video_title_score_map = {}

    for point in video_result.points:
        video_id = str(point.id)
        video_payload_map[video_id] = point.payload or {}
        video_title_score_map[video_id] = video_score_map.get(video_id, 0.0)

    fused_scene_results = []

    for point in scene_result.points:
        payload = point.payload or {}
        video_id = str(payload.get("video_id", ""))

        if not video_id:
            continue

        scene_id = str(point.id)
        scene_score = scene_score_map.get(scene_id, 0.0)
        title_score = video_title_score_map.get(video_id, 0.0)

        fused_score = (
            SCENE_WEIGHT * scene_score +
            TITLE_WEIGHT * title_score
        )

        fused_scene_results.append({
            "scene_id": scene_id,
            "video_id": video_id,
            "scene_index": payload.get("scene_index"),
            "scene_score": scene_score,
            "title_score": title_score,
            "score": fused_score,
            "title": video_payload_map.get(video_id, {}).get("title"),
            "url": video_payload_map.get(video_id, {}).get("url"),
        })

    fused_scene_results.sort(key=lambda x: x["score"], reverse=True)

    return fused_scene_results[:top_k]