# Video Retrieval Pipeline

A small weekend experiment where I tried to make videos searchable in a way that actually makes sense.

The idea is simple: break videos into scenes, grab the clearest frame from each scene, turn those frames into embeddings, and throw everything into a vector database so you can search it later.

Right now it is basically a local video search prototype.

## Pipeline

The pipeline currently:

1. Reads video files from a directory  
2. Splits the video into scenes  
3. Finds the clearest frame in each scene  
4. Generates embeddings for those frames using OpenCLIP  
5. Stores the frame embeddings and title embeddings in Qdrant  

Once indexed, you can query the vector database and retrieve relevant frames.

## Future Work

If I keep expanding this, the plan is to turn it into something closer to a real video search system.

Possible upgrades:

- Crawl the internet with Scrapy  
- Download videos using yt-dlp  
- Automatically index everything  
- Add a web interface for searching and viewing results  
- Add additional embeddings such as:
  - facial embeddings
  - transcript embeddings
  - audio embeddings
  - maybe other multimodal signals

More signals should mean better retrieval.

## Current Implementation

- Scene Detection: PySceneDetect  
- Embeddings: OpenCLIP (ViT-B-16, laion2b_s34b_b88k)  
- Vector Database: Qdrant  
- Environment Manager: uv  

At the moment the system:

- reads videos from the `test-videos` directory  
- indexes them into an **in-memory Qdrant instance**  
- provides a very basic **command line query interface**

It is not pretty, but it works.

## Use Cases

- Better video recommendations  
- Personal video search  
- Finding that one TikTok you watched three days ago but now the algorithm has decided it never existed

Basically: making videos searchable like text.

## Disclaimer

This is just a weekend project built to learn more about video processing, embeddings, and vector databases.

It is held together with curiosity and a questionable amount of Python.