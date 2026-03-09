from pathlib import Path
from src.indexer import index_video, query_video

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}

def main():
    test_videos_dir = Path("test-videos")
    
    video_files = [
        f for f in test_videos_dir.iterdir()
        if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
    ]
    
    print(f"Found {len(video_files)} video files in {test_videos_dir}")
    
    for video_path in video_files:
        title = video_path.name
        print(f"Indexing: {title}")
        index_video(str(video_path), title=title, url="")
        print(f"Successfully indexed: {title}")

    print("\n\n\n\n\n\n\n\n\n")
    while True:
        query = input("Enter a search query (or 'exit' to quit): ").strip()

        if query.lower() == "exit":
            break

        results = query_video(query=query, top_k=5)

        if not results:
            print("No results found")
            print("##############################")
            continue

        for i, r in enumerate(results[:1], 1):
            print(f"{i}. {r.get('title')}")
            print(f"   video_id: {r.get('video_id')}")
            print(f"   scene_index: {r.get('scene_index')}")
            print(f"   score: {r.get('score'):.3f}")
            print(f"   url: {r.get('url')}")
            print()

        print("##############################")

if __name__ == "__main__":
    main()