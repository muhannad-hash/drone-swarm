# Drone Swarm: Search & Rescue

A team of simulated quadcopters searches a hilly, wooded 60 × 60 m field for missing people, in
wind and on limited batteries. Each drone sweeps its own strip and finds people in photos from its
own downward camera. If a drone fails or runs low on battery, the others take over its area.
Built on [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) (PyBullet physics plus Crazyflie PID control).

![Drone 2 loses power mid-mission and the others take over its area](docs/preview.gif)

**[Watch the full video (1:40)](docs/mission.mp4)**: 5 drones in 4 m/s wind. One runs low on battery and
flies home, another loses power, and the rest finish the search: 8 of 8 people found, no false alarms,
100% of the area searched, then everyone lands back at base.

## Setup (macOS Intel, Python 3.12)
```bash
uv venv --python 3.12 .venv
git clone --depth 1 https://github.com/utiasDSL/gym-pybullet-drones.git external/gym-pybullet-drones
# pybullet's bundled zlib clashes with newer macOS SDKs; this flag works around it
CFLAGS="-Dfdopen=fdopen" uv pip install --python .venv pybullet
uv pip install --python .venv numpy scipy transforms3d matplotlib gymnasium pillow control pytest onnxruntime onnx
# torch/stable-baselines3 are skipped (no Intel-Mac wheels); YOLO training runs on Colab instead
uv pip install --python .venv --no-deps -e external/gym-pybullet-drones
```
Video recording also needs `ffmpeg` (`brew install ffmpeg`).

## Run
```bash
.venv/bin/python run_search.py                         # 3D window
.venv/bin/python run_search.py --no-gui                # headless, about a minute
.venv/bin/python run_search.py --fail-drone 2          # drone 2 loses power halfway through its sweep
.venv/bin/python run_search.py --charge 100,100,100,25,100   # drone 3 starts with 25% battery
.venv/bin/python run_search.py --wind 6 --wind-from 180      # stronger wind from the south
.venv/bin/python run_search.py --seed 3                # another landscape
.venv/bin/python run_search.py --record                # video for sharing: results/mission.mp4
.venv/bin/python -m pytest -q tests
```
Each run prints a mission report and saves three pictures in `results/`: `overview.png` (the scene),
`coverage.png` (map with flight paths and finds) and `detections.png` (the photos behind each report).

## How it works
- **Planning** (`swarm/planner.py`): the area is split into one strip per drone, each swept in a
  lawnmower pattern.
- **Likely areas first** (`--priority`, `swarm/priority.py`): lost people tend to stay near trails and
  buildings, and most simulated people are placed there. A lawnmower sweep plus the hop back to its first
  lane forms a loop; with `--priority` each drone starts that loop where the expected time to find
  someone is lowest on a likelihood map built from the trail and cabins. **It made no measurable
  difference here**: over 8 landscapes with 5 drones the average time to find someone was 20.1 s with it
  and 19.1 s without; with 2 drones (6 landscapes) 42.7 s both ways. The trail crosses every strip, so a
  plain sweep reaches it about as early. So it is off by default.
- **Vision** (`swarm/vision.py`): each drone takes a 256 × 192 photo every second. The detector learns
  the ground's colours from the photo, flags patches that don't fit, and keeps person-sized ones with
  clothing-like colours. A spot is reported once it was seen in two photos. The search never uses the
  people's true positions; they are only used to score the reports. People under trees can be missed.
- **Wind and batteries** (`swarm/battery.py`, `sim/mission.py`): a steady wind with gusts pushes on each
  drone and drains its battery faster. A drone keeps enough charge to fly home against the wind with a
  margin; when it gets close to that, it hands off its remaining area and returns.
- **Handoffs** (`share_path` in `swarm/planner.py`): a drone's unsearched path is cut into equal pieces,
  given to the nearest drones that have the battery for it. Each drone does extra work and flies home on
  its own altitude layer (1 m apart), so drones crossing each other's strips can't collide.

## Video
`--record` opens the 3D window and saves a 1080 × 1080 MP4 at 2× speed with a moving camera, the live
feed of one drone's camera, a map that fills in as the area is searched, battery levels, captions, and a
results card at the end. At the start the video pauses to point out each part of the screen. It pauses
again at the key moments, with the camera moving in and a caption explaining: the first person found, a
drone failing or running low on battery (and who takes over its area), the search finishing, and all
drones back at base. `--video-size 1080 1350` suits a phone feed; `--video-speed` changes the pace.
A one-minute video takes about 20 minutes to make.

## Trained detector (YOLO), on real drone photos
The colour detector was tuned on this simulated scenery and won't work on real photos. The YOLO
detector is trained on [HERIDAL](https://doi.org/10.5281/zenodo.5662351): 1,546 real drone photos
of people in wilderness (4000 × 3000 px, every person boxed), plus the simulator's photos, so one model
works on both. People in HERIDAL are only 27–190 px across, so photos are cut into overlapping
1024 px tiles for training and for detection, rather than shrunk.

1. Optional: `.venv/bin/python make_dataset.py` renders about 2,400 simulated drone photos with exact
   person boxes into `results/yolo_dataset.zip`.
2. Open `notebooks/train_yolo.ipynb` in Colab with a T4 GPU and run all cells. It downloads HERIDAL
   (8.3 GB), tiles it, trains YOLO11s (about 2–3 hours), scores it, and downloads `person.onnx`.
   Put that in `models/`.
3. Score it on HERIDAL's 101 test photos, which it never saw in training:
   ```bash
   .venv/bin/python -m training.heridal fetch-test     # once; only the test photos (~0.5 GB)
   .venv/bin/python evaluate_detector.py               # AP50, people found, false alarms per photo
   ```
4. Use it in the simulation: `.venv/bin/python run_search.py --detector yolo`

HERIDAL is CC BY 3.0: Božić-Štulić, D., Marušić, Ž., & Gotovac, S. (2019). Deep Learning Approach in
Aerial Imagery for Supporting Land Search and Rescue Missions. *International Journal of Computer
Vision*, 127, 1256–1278. Pascal VOC copy on Zenodo by P. Pyrrö (doi:10.5281/zenodo.5662351).

## Results
21 headless missions on landscapes the detector wasn't tuned on, mostly in 4 m/s wind (one calm, one at 6 m/s); five of them with a
drone failure, a low battery or both, and 2 to 8 drones:
- 160 of 168 people found (95%), no false alarms
- 100% of the area photographed in every mission, including after failures and handoffs
- drones never closer than 1.24 m to each other in the air

## Simplifications
- Flight physics is the 9 cm Crazyflie's; the 1 m drones on screen are only a visual model.
- Cameras are perfectly stabilised; positions and terrain height are known exactly.
- The battery model is a simple power curve, not a measured one.

## Layout
- `swarm/`: planning and perception, simulator-agnostic (numpy, plus scipy in `vision.py`)
  - `planner.py`: strips, lawnmower paths, path follower, handoffs, coverage grid
  - `priority.py`: likelihood map and priority sweep order
  - `battery.py`: battery model and return-home reserve
  - `vision.py`: camera geometry, colour detector, merging of sightings
  - `yolo.py`: ONNX YOLO detector, with tiling for large photos
- `sim/`: the simulated world
  - `scene.py`: terrain, trees, cabins, people, drone models, camera rendering
  - `mission.py`: wind, mission loop, failures, handoffs, return home
  - `video.py`: video recording
- `run_search.py`: command line, report and pictures
- `make_dataset.py`: simulated training photos
- `training/`: HERIDAL download and tiling (`heridal.py`), detector scores (`metrics.py`)
- `notebooks/train_yolo.ipynb`: training on Colab; `evaluate_detector.py`: scoring on real photos

## Roadmap
1. ~~Static strip split and lawnmower sweep~~
2. ~~Drone failure: survivors share the failed drone's remaining area~~
3. ~~Wind, batteries and return-home~~; likely-areas-first tried (no gain on these maps); next: no-fly zones and uneven areas
4. ~~Camera images instead of a distance check~~; ~~YOLO training pipeline on real aerial photos (HERIDAL)~~; next: train it and publish the score
5. Plain-language mission commands through an LLM ("search the north field first")
6. PX4 + ROS 2 + Gazebo (Docker), then real hardware (Crazyflies)
