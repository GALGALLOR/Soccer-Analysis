# Soccer-Analysis

Soccer-Analysis takes match footage and produces a video with team-colored player IDs, yellow referee markers and a green triangle above the ball. The current pipeline estimates team membership from shirt colors. A track ID follows a detection within a clip and can change when a player disappears and returns.

## Running the project

[main.py](main.py) reads `input_videos/KnoxvIC.mp4`, loads `models/best.pt` and writes `output_videos/KnoxvIC.mp4`. Run from the repository root with OpenCV, NumPy, pandas, scikit-learn, Ultralytics and a Supervision version exposing `sv.ByteTrack`. Make sure the input, model, output and stubs directories exist.

```powershell
.\.venv\Scripts\python.exe main.py
```

**When changing footage, weights or tracker settings**, set `read_from_stub=False` in [main.py](main.py) for the first run. The default is `True`, which reuses `stubs/track_stubs.pkl` whenever it exists without checking its source. A shorter cache can cause an indexing error. A cache of the same length can silently put annotations on the wrong players. Re-enable reuse after regenerating tracks for the same clip and settings.

## How the current pipeline works

1. **Decode and detect.** [OpenCV](utils/video_utils.py) loads all frames into memory. On a cache miss, the [tracker](trackers/tracker.py) runs Ultralytics YOLO in batches of 20 and collects the results before tracking. The expected classes are `player`, `goalkeeper`, `referee` and `ball`.
2. **Track objects.** Goalkeepers join the player class. Supervision ByteTrack associates detections across frames. The code stores player and referee boxes by track ID and one ball box under ID 1. When multiple tracked balls appear, the last box wins. These raw tracks are cached before team assignment.
3. **Ball interpolation (in development).** The experimental pipeline uses pandas to fill missing ball boxes. It linearly interpolates the four box coordinates between observations and extends nearby observations to the ends of the clip. Long gaps can create plausible-looking paths without direct evidence.
4. **Learn kit colors.** The [team assigner](team_assigner/team_assigner.py) samples torso crops every 12 frames, filters likely background and rejects unreliable crops. It keeps up to five observations per track over 600 frames. After at least six tracks have two samples each, KMeans groups their median colors in CIE Lab space. It rejects poorly separated or unbalanced clusters and matches accepted centers to earlier team IDs so labels stay consistent.
5. **Assign and render.** A clear color match is cached for 72 frames in this application (2.4 seconds at 30 FPS). Uncertain players appear gray. A single drawing loop copies each frame, draws player IDs, referees and the ball, and collects the annotated frames for MP4 export at 24 FPS.

See the [team assignment guide](team_assigner/README.md) for thresholds, supplying known kit colors and regression tests. The [color assignment notebook](development_and_analysis/color_assignment.ipynb) supports experiments.

## Training history

Previous training used Roboflow’s **football-players-detection v1**, dated December 5, 2022 at 11:49 PM. The export report dated January 13, 2023 at 00:09 GMT lists 663 images with YOLOv8-format annotations. It lists no preprocessing steps and describes three versions per source image, with a 50% chance of horizontal flipping and random brightness adjustments from −20% to +20%.

The annotation format alone does not establish the architecture or training settings of the local weights. Record the checkpoint, dataset version and training configuration for each new run.

## Future directions

### 1. Establish a reliable baseline

- Preserve source FPS during export. The local Knox clip has 1,227 frames at 30 FPS. Writing them at 24 FPS stretches playback from 40.9 to 51.1 seconds.
- Profile decoding, YOLO inference, tracking, team assignment, drawing and encoding separately. Measure peak RAM and compare fresh runs with cached runs on the same hardware. A cache hit skips inference and tracking.
- Key caches by video content, model weights and relevant settings. Validate frame counts and test with two different videos of equal length.

### 2. Train and evaluate on Knox College footage

Manually annotate Knox College matches using separate player, goalkeeper, referee and ball labels. Include wide shots, small or obscured balls, overlapping players, different kits, shadows and changes in camera angle. Reserve short sequences with consistent player IDs and team labels for tracking and team evaluation.

Split by match **before** sampling frames or augmenting images so neighboring frames and their variants stay in one split. Compare the existing weights with further training on the Roboflow data, Knox fine-tuning and mixed-data training. Use the same held-out Knox matches for each comparison. Report per-class precision, recall and mAP50–95, especially ball recall. Keep a separate non-Knox test set to check whether improvements transfer.

### 3. Compare tracking algorithms

Keep Supervision ByteTrack as the baseline. Test Ultralytics tracking with ByteTrack and BoT-SORT, then compare other SORT variants such as OC-SORT and Deep SORT. Hold detector weights, clips and detection thresholds constant. Use identical detections where possible. Compare ID switches, IDF1, HOTA and processing speed on labeled sequences, especially after occlusions and player crossings.

### 4. Improve team assignment

Keep the current KMeans model as the baseline. Compare single-crop player decisions with voting across several clear observations while holding the team centers fixed. Then compare KMeans with Gaussian mixture models and agglomerative clustering using the same crops and color features. The [color analysis notebook](development_and_analysis/color_assignment.ipynb) is a starting point.

Map cluster labels to the actual teams before scoring. Report the fraction left unknown alongside team accuracy per track, how often assignments change incorrectly and the effect on possession percentages. Review goalkeepers separately because their kits can differ from both outfield teams.

### 5. Scale to longer matches

The 1,227 decoded frames at 1916 x 1052 pixels occupy about 6.91 GiB. Keeping both input and annotated frames takes about 13.82 GiB before detection results and temporary buffers. This estimate covers the two frame lists in this repository.

- Decode and track in batches, preserve ByteTrack state and release each batch's detection results. Retain compact tracks for interpolation. A second pass can draw and write each frame immediately.
- Keep a single drawing loop as new overlays are added. Blend only the affected panel areas.
- Several constant-cost passes over F frames and P players still take O(F x P) work. Combine position extraction, camera correction and field projection only if profiling justifies it.

### 6. Add possession and movement analysis

- **Possession.** Evaluate ball proximity to players' feet against manually labeled sequences. Allow unknown or contested possession when evidence is weak. Store timestamped segments so corrected team assignments can update historical totals. Use running counts or cumulative sums for O(F) counting instead of rescanning all previous frames for O(F^2) work.
- **Movement.** Estimate camera motion with optical flow, project player foot positions onto a calibrated pitch and validate distances against known markings. Use source timestamps for speed. Assuming 24 FPS for 30 FPS footage would underestimate speed by 20%. Keep enough future observations for ball interpolation and windowed speed estimates.
