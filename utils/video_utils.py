import cv2


def read_video(video_path):
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open {video_path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def save_video(frames, output_path, fps=24):
    out = None
    try:
        for frame in frames:
            if out is None:
                height, width = frame.shape[:2]
                out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'),
                                      fps, (width, height))
                if not out.isOpened():
                    raise OSError(f"Cannot write {output_path}")
            out.write(frame)
        if out is None:
            raise ValueError("No video frames to write")
    finally:
        if out is not None:
            out.release()
