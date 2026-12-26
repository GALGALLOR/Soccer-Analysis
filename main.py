from trackers import Tracker
from utils import read_video, save_video

def main():
    #video_frames = read_video("input_videos/Test2_Uwec.mp4")
    video_frames = read_video("input_videos/vid1.mp4")
    tracker = Tracker('models/best.pt')
    tracks = tracker.get_object_tracks(video_frames, read_from_stub=True, stub_path='stubs/track_stubs.pkl')
    #draw annotations on video frames
    output_video_frames = tracker.draw_annotations(video_frames, tracks)
    save_video(output_video_frames, "output_videos/vid1_output_2.mp4")

if __name__ == "__main__":
    main()

  
 