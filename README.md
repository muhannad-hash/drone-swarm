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

## Trained detector (YOLO)
The colour detector was tuned on this simulated scenery and won't transfer to real photos. To train a
YOLO model instead:
1. `.venv/bin/python make_dataset.py` renders about 2,400 drone photos with exact person boxes
   (validation photos come from different landscapes) into `results/yolo_dataset.zip`.
2. Open `notebooks/train_yolo.ipynb` on Colab with a GPU, upload the zip, run all cells, and put the
   downloaded `person.onnx` in `models/`.
3. `.venv/bin/python run_search.py --detector yolo`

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
  - `yolo.py`: ONNX YOLO detector
- `sim/`: the simulated world
  - `scene.py`: terrain, trees, cabins, people, drone models, camera rendering
  - `mission.py`: wind, mission loop, failures, handoffs, return home
  - `video.py`: video recording
- `run_search.py`: command line, report and pictures
- `make_dataset.py`, `notebooks/train_yolo.ipynb`: YOLO training data and training

## Roadmap
1. ~~Static strip split and lawnmower sweep~~
2. ~~Drone failure: survivors share the failed drone's remaining area~~
3. ~~Wind, batteries and return-home~~; likely-areas-first tried (no gain on these maps); next: no-fly zones and uneven areas
4. ~~Camera images instead of a distance check~~; next: train the YOLO detector, then test on real aerial photos
5. Plain-language mission commands through an LLM ("search the north field first")
6. PX4 + ROS 2 + Gazebo (Docker), then real hardware (Crazyflies)
