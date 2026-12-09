#!/bin/bash

# Set up conda environment with Python 3.9 and CUDA 11.7
conda create -n camera_base python=3.10 -y
conda activate camera_base

pip install -U openmim
pip install torch==2.1.0+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
pip install torchvision==0.16.0+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
mim install mmengine
mim install 'mmcv==2.1.0'

cd ..
git clone https://github.com/open-mmlab/mmdetection.git 
cd mmdetection 
git checkout v3.3.0  # Switch to version 3.3.0 
pip install -r requirements/build.txt 
pip install -v -e . -i https://pypi.tuna.tsinghua.edu.cn/simple 
cd ..  
git clone https://github.com/open-mmlab/mmsegmentation.git 
cd mmsegmentation 
git checkout v1.0.0  # Switch to version 1.0.0 
pip install -v -e . -i https://pypi.tuna.tsinghua.edu.cn/simple 
cd ..

# Clone fcos3d repository as mmdetection3d
# git clone https://gitlab.sw-motion.cn/Perception_Model/fcos3d.git mmdetection3d
cd mmdetection3d
pip install -v -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install numpy==1.26.4
pip install albumentations
pip install ipdb
pip install onnxruntime
