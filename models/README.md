Put the trained detector here as `person.onnx` (from `notebooks/train_yolo.ipynb` on Colab), then:

- score it on real drone photos: `.venv/bin/python -m training.heridal fetch-test` (once), then
  `.venv/bin/python evaluate_detector.py`
- use it in the simulation: `.venv/bin/python run_search.py --detector yolo`

A model trained on HERIDAL carries its CC BY 3.0 attribution (see the main README).
