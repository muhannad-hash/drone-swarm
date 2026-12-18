# Drone Swarm: Search & Rescue

Multi-drone coverage search in simulation. A portfolio project and possible startup (search and rescue / wildfire / agriculture scouting).

- Python 3.12 venv in `.venv`; run with `.venv/bin/python`. Simulator: gym-pybullet-drones, cloned in `external/` and installed editable with `--no-deps`.
- No torch on this machine (2018 Intel Mac, no Intel-Mac wheels). Don't add torch or stable-baselines3 locally; RL and YOLO training goes to Colab.
- If pybullet needs reinstalling: `CFLAGS="-Dfdopen=fdopen" uv pip install --python .venv pybullet` (macOS SDK and zlib clash).
- Planning and perception live in `swarm/` (numpy, plus scipy in `vision.py` and onnxruntime in `yolo.py`; unit tested). The simulated world, mission loop and video recorder are in `sim/`; `run_search.py` is the command line. Detector training tools (HERIDAL real drone photos, scoring) are in `training/`; `evaluate_detector.py` scores a model on HERIDAL's test photos (`results/heridal_test`, fetched with `python -m training.heridal fetch-test`). Keep `swarm/` simulator-agnostic so it can move to PX4/ROS 2 later.
- Run `.venv/bin/python -m pytest -q tests` and `.venv/bin/python run_search.py --no-gui` after changes.
- A headless run takes about a minute; `--record` opens the 3D window and takes about 20 minutes.
- Next up: see the Roadmap in README.md (train the YOLO detector on Colab with `notebooks/train_yolo.ipynb`, then no-fly zones).
