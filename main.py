from pathlib import Path
from src.frame_extraction import extract_scene_frames

def main():
    current_directory = Path('./test-videos')

    for file_path in current_directory.iterdir():
        if file_path.is_file():
            print(f"Processing file: {file_path.name}")
            frames = extract_scene_frames(str(file_path))
            print(f"Extracted {len(frames)} frames from {file_path.name}")

if __name__ == "__main__":
    main()