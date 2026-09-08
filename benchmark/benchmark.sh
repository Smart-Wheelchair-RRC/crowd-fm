#!/bin/bash
# enable conda command
source ~/miniconda3/etc/profile.d/conda.sh
conda activate flownav
source devel/setup.bash
rosrun crowd_fm benchmark.py