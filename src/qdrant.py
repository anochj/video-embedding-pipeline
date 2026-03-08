from qdrant_client import QdrantClient, models

SCENE_COLLECTION = "scenes"

client = QdrantClient(":memory:")

# create collection if it doesn't exist
if not client.collection_exists(SCENE_COLLECTION):
    client.create_collection(
        collection_name=SCENE_COLLECTION,
        vectors_config=models.VectorParams(
            size=512,
            distance=models.Distance.COSINE
        ),
    )

