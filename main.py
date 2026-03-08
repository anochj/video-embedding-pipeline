from scenedetect import detect, AdaptiveDetector, FrameTimecode
from PIL import Image
import imagehash
import numpy as np
import cv2 as cv

# Source - https://stackoverflow.com/q/72851122
# Posted by xkycc, modified by community. See post 'Timeline' for change history
# Retrieved 2026-03-08, License - CC BY-SA 4.0

def calculate_frame_difference(frame1: np.ndarray, frame2: np.ndarray) -> int:
    frame1_warped = cv.cvtColor(frame1, cv.COLOR_BGR2GRAY)
    frame1_blur = cv.GaussianBlur(frame1_warped, (3, 3), 0)

    frame2_warped = cv.cvtColor(frame2, cv.COLOR_BGR2GRAY)
    frame2_blur = cv.GaussianBlur(frame2_warped, (3, 3), 0)

    hash0 = imagehash.average_hash(Image.fromarray(frame1_blur))
    hash1 = imagehash.average_hash(Image.fromarray(frame2_blur))

    return hash0 - hash1


def get_start_end_frames(scene: tuple[FrameTimecode, FrameTimecode]) -> tuple[int, int]:
    start_frame = scene[0].get_frames()
    end_frame = scene[1].get_frames()

    return int(start_frame), int(end_frame)

def main():
    VIDEO_PATH = './Kolamavu kokila - Enakku ippo Kalyana vayasu - video song - Nayanthara,Yogibabu. [ivgJ7y0QqeM].mp4'
    scene_list = detect(VIDEO_PATH, AdaptiveDetector(), show_progress=True)


    NUM_SECTIONS_PER_SCENE = 15
    MIN_SECTION_FRAMES = 4


    current_scene_idx = 0
    cap = cv.VideoCapture(VIDEO_PATH)
    frame_count = frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    
    # scene -> N sections per scene
    # [ [f1, f2, f3], [f4, f5] ]
    org_frames: list[list[list[np.ndarray]]] = []

    for i in range(frame_count):
        success, frame = cap.read()

        # if the frame was not read successfully, skip to the next iteration
        if not success:
            continue

        # update the current scene
        start_frame, end_frame = get_start_end_frames(scene_list[current_scene_idx])
        if i > end_frame - 1:
            current_scene_idx += 1
            if current_scene_idx >= len(scene_list):
                break
            start_frame, end_frame = get_start_end_frames(scene_list[current_scene_idx])

        # splitting into sections
        num_frames_in_scene = end_frame - start_frame
        if num_frames_in_scene <= 0:
            continue

        num_sections = NUM_SECTIONS_PER_SCENE 

        if num_frames_in_scene // NUM_SECTIONS_PER_SCENE < MIN_SECTION_FRAMES:
            num_sections = max(1, num_frames_in_scene // MIN_SECTION_FRAMES)

        # putting each frame into their sections
        if len(org_frames) < current_scene_idx + 1:
            org_frames.append([[] for _ in range(num_sections)])

        section_idx = min((i - start_frame) * num_sections // num_frames_in_scene, num_sections - 1)
        org_frames[current_scene_idx][section_idx].append(frame)


    top_candidates = []

    # finding the best frames
    for scene_idx, scene in enumerate(org_frames):
        top_scene_candidates = []

        # finding the clearest frame in each section of the scene using the variance of the Laplacian
        for section_idx, section in enumerate(scene):
            highest_frame_score = -1
            best_frame = None

            if not section:
                continue

            laplacians = [cv.Laplacian(frame, cv.CV_64F).var() for frame in section]
            max_laplacian = max(laplacians) or 1

            for frame, laplacian_var in zip(section, laplacians):
                difference_score = min(
                    [calculate_frame_difference(frame, candidate) for candidate in top_scene_candidates] or [0]
                )

                laplacian_norm = laplacian_var / max_laplacian
                difference_norm = difference_score / 64

                score = (0.5 * laplacian_norm) + (difference_norm * 2)

                # print(f"Scene {scene_idx+1}, Section {section_idx+1}: Laplacian Var={laplacian_var:.2f}, Difference Score={difference_score}, Normalized Laplacian={laplacian_norm:.4f}, Normalized Difference={difference_norm:.4f} => Final Score={score:.4f}")

                if score > highest_frame_score:
                    highest_frame_score = score
                    best_frame = frame.copy()

            if best_frame is not None:
                top_scene_candidates.append(best_frame)

        top_candidates.extend(top_scene_candidates)

    # de-duplicating
    deduped_candidates = []

    for candidate in top_candidates:
        is_duplicate = False

        for kept_candidate in deduped_candidates:
            if calculate_frame_difference(candidate, kept_candidate) < 4:
                is_duplicate = True
                break

        if not is_duplicate:
            deduped_candidates.append(candidate)

    top_candidates = deduped_candidates

    # saving the best frames
    for idx, candidate in enumerate(deduped_candidates):
        cv.imwrite(f"scenes/best_frame_{idx+1}.jpg", candidate)



if __name__ == "__main__":
    main()