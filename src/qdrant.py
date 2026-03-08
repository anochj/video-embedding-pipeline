from qdrant_client import QdrantClient, models

VIDEO_COLLECTION = "videos"
SCENE_COLLECTION = "scenes"

client = QdrantClient(":memory:")

# create collection if it doesn't exist
if not client.collection_exists(SCENE_COLLECTION):
    client.create_collection(
        collection_name=SCENE_COLLECTION,
        vectors_config={
            "title": models.VectorParams(
                size=512,
                distance=models.Distance.COSINE
            ),
            "scene": models.VectorParams(
                size=512,
                distance=models.Distance.COSINE
            )
        }
    )

