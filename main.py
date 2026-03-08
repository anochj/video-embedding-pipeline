from pathlib import Path
from src.indexer import index_video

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

if __name__ == "__main__":
    main()