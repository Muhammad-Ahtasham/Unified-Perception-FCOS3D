#!/bin/bash

# Create and activate conda environment
conda create -n fcos3d_latest python=3.9 -y
conda activate fcos3d_latest

# Install OpenMIM
pip install -U openmim

# Install PyTorch with CUDA 11.7
pip install torch==2.0.0+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
pip install torchvision==0.15.0+cu117 --extra-index-url https://download.pytorch.org/whl/cu117

# Install mmengine and mmcv
mim install mmengine
mim install 'mmcv==2.0.0'

# Clone and install compatible version mmdetection3d
# mmdetection3d
git clone https://gitlab.sw-motion.cn/Perception_Model/fcos3d.git mmdetection3d
cd mmdetection3d
pip install -v -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install numpy==1.26.4

echo "Env Installed"
