# Team assignment

`main.py` calls `assign_team_color(frame, detections, frame_num)` on every frame,
then `get_player_team(frame, bbox, player_id, frame_num)` for each player.
The latter returns `1`, `2`, or `None`. Unknown players are rendered gray.
Frame numbers must be monotonically increasing; use a new assigner for a new video.

## Reassignment and fitting

Each successful player assignment records its frame number and expires after
`team_reassign_every` frames. Invalid or ambiguous observations after expiry return
`None` without renewing the old assignment. The current application uses 72 frames
(2.4 seconds at 30 FPS); the class default is 120 (4 seconds at 30 FPS).

Automatic fitting samples every 12 frames and retains up to five observations per
track within a rolling 600-frame window. A fit requires at least six distinct track
IDs with observations on at least two sampled frames each. Each track contributes
one median color, regardless of its visibility duration.

Both candidate clusters must have at least two tracks and at least 20% of the
observed tracks. Their CIE Lab centers must be separated by at least 25 units and
twice the larger within-cluster RMS spread. Fits are attempted at most once
per reassignment interval once enough observations exist. Rejected fits preserve
the previous model. Accepted centers are matched to the previous centers using
the lower-cost of the two possible permutations, preserving team IDs. A center
movement greater than `max_color_distance` (40 Lab units by default) is rejected.

This is evidence-based initialization, not proof of team membership. Two radically
different appearances of one kit could still form two clusters; fragmented tracker
IDs can also overcount people. Goalkeepers, patterned kits and severe lighting
changes remain difficult. Supply representative colors from both known teams when
reliable initial identities are required:

```python
team_assigner = TeamAssigner(
    team_reassign_every=120,
    team_colors=[(30, 35, 210), (220, 220, 220)],  # BGR examples; replace for your kits
)
```

Supplied colors fix team identities in list order and disable automatic model
refitting. Individual players still expire and are reclassified normally.

## Color extraction

The torso uses the central 60% of box width and rows 20%-50% of box height at every
scale. For a 140-pixel-high box this is rows 28:70, not the old 20:70 band. The
region is derived before clamping to frame bounds. Boxes below 6 pixels wide or
16 high, and clipped torso regions below 3 pixels wide or 4 high, are skipped.

Corner voting and per-crop two-color K-means have been removed. Homogeneous strips
outside both sides of the box identify background only when their Lab medians
agree within 10 units. Torso pixels within 12 units of this background are excluded;
at least 12 pixels and 30% of the original torso must remain. A green shirt is not
removed merely for being green. If it is indistinguishable from the surrounding
pitch, the observation is unknown.

The remaining BGR pixel median represents the shirt, provided at least 60% of
pixels lie within 25 Lab units of it. This guards against strongly mixed crops but
does not replace segmentation. Assignment requires proximity within 40 Lab units
of the nearest team and a distance advantage of at least 10 units over the other.
These are conservative heuristics that need evaluation on labeled match footage.

Run the regression tests from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
