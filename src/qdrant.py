from qdrant_client import QdrantClient, models
from src.embedding import CLIP_EMBEDDING_DIM

VIDEO_COLLECTION = "videos"
SCENE_COLLECTION = "scenes"
FACE_COLLECTION = "faces"

client = QdrantClient(":memory:")

# videos collection
if not client.collection_exists(VIDEO_COLLECTION):
    client.create_collection(
        collection_name=VIDEO_COLLECTION,
        vectors_config=models.VectorParams(
            size=CLIP_EMBEDDING_DIM,
            distance=models.Distance.COSINE
        )
    )

# scenes collection
if not client.collection_exists(SCENE_COLLECTION):
    client.create_collection(
        collection_name=SCENE_COLLECTION,
        vectors_config=models.VectorParams(
            size=CLIP_EMBEDDING_DIM,
            distance=models.Distance.COSINE
        )
    )

# TODO: faces collection
# if not client.collection_exists(FACE_COLLECTION):
#     client.create_collection(
#         collection_name=FACE_COLLECTION,
#         vectors_config={
#             "face": models.VectorParams(
#                 size=512,
#                 distance=models.Distance.COSINE
#             )
#         }
#     )