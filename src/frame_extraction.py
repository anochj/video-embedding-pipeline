from scenedetect import detect, AdaptiveDetector, FrameTimecode
import numpy as np
import cv2 as cv

def get_start_end_frames(scene: tuple[FrameTimecode, FrameTimecode]) -> tuple[int, int]:
    start_frame = scene[0].get_frames()
    end_frame = scene[1].get_frames()

    return int(start_frame), int(end_frame)

def extract_scene_frames(video_path: str) -> list[np.ndarray]:
    scene_list = detect(video_path, AdaptiveDetector(), show_progress=True)

    cap = cv.VideoCapture(video_path)
    frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    best_frames = []

    current_scene = scene_list.pop(0)
    start_frame, end_frame = get_start_end_frames(current_scene)

    for _ in range(start_frame):
        success, frame = cap.read()
        if not success:
            raise ValueError("Could not read frame from video.")

    highest_laplacian, clearest_frame = -1, None

    for i in range(start_frame, frame_count):
        success, frame = cap.read()
        # print(f"Processing frame {i}/{frame_count} for scene {current_scene[0]} - {current_scene[1]} for path {video_path}")

        if not success:
            continue

        if i >= end_frame:
            if clearest_frame is not None:
                best_frames.append(clearest_frame)

            highest_laplacian = -1
            clearest_frame = None

            if scene_list:
                current_scene = scene_list.pop(0)
                start_frame, end_frame = get_start_end_frames(current_scene)
            else:
                break

        laplacian = cv.Laplacian(frame, cv.CV_64F).var()

        if laplacian > highest_laplacian:
            highest_laplacian = laplacian
            clearest_frame = frame

    if clearest_frame is not None:
        best_frames.append(clearest_frame)

    return best_frames