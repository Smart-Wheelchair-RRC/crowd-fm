# Model checkpoints

Place the trained Crowd-FM weights here before running the ROS interface:

```
flownav/flownav/checkpoints/final/
├── filtered_dynamic_7.ckpt   # flow-matching generator
└── scoring_best.ckpt          # trajectory scoring function
```

Both paths can be overridden at runtime:

```
roslaunch crowd_fm ros_interface.launch \
    flow_model_path:=/path/to/flow.ckpt \
    score_model_path:=/path/to/scorer.ckpt
```

Weights are gitignored (`*.ckpt`) and must be downloaded separately:

- Download link (Google Drive): https://drive.google.com/drive/folders/176R73r5DrgrmkeP7Vn9sZ96C6Ob_WZeq?usp=sharing

To retrain from scratch, see `flownav/README.md` (`python -m flownav.tools.train`, then
`python -m flownav.tools.scoring_model_trainer`).
