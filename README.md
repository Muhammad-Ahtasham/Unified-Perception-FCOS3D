# mmdetection3d

## Introduction
**FCOS3D** is a general framework for monocular 3D object detection, built on a fully convolutional single-stage detector. To fine-tune **FCOS3D** on a custom dataset, you will need to prepare your data with 3D bounding box annotations (including attributes like dimensions, orientation, and position). The dataset should follow the same format as commonly used benchmarks (e.g., nuScenes). In this repository we used kitti formate and nuscenes formate to finetune our dataset. The training process involves adapting the data pipeline to your dataset, fine-tuning the model's weights using pre-trained parameters, and adjusting hyperparameters to optimize performance for your specific use case. FCOS3D's simplicity makes it a flexible framework for extending to custom tasks.

**CondLane**
CondLane, short for Conditional Lane Detection, is a deep learning framework designed to detect lane lines in road scenes.
Unlike traditional lane detection models that treat the task as either semantic segmentation or curve fitting, CondLane formulates lane detection as a query-based instance segmentation problem. CondLane typically uses instance-level lane masks: Each lane line is represented as a separate binary or color-coded mask. Our version of CondLane include additional label maps for: Lane type (solid, dashed, merge, etc.), Lane color (white, yellow, etc.), Roadside features (curb, fence, wall, etc.)

**YOLOX**
The YOLOX Head in this fusion model is a lightweight, anchor-free object detection head responsible for predicting traffic light states across five classes — red, green, yellow, off, and unclear. It takes multi-scale feature maps from the backbone or fusion network and produces three outputs for each spatial location: class probabilities, bounding box coordinates, and objectness confidence. The head uses parallel convolutional branches for classification and regression, followed by loss computation (classification, IoU-based box regression, and objectness).

## Setting up the Environment
To set the environment and necessary requirements, there are several ways:
1. You can use these commands:
```bash
git clone https://<username>:<your_token>@gitlab.sw-motion.cn/Perception_Model/fcos3d.git mmdetection3d
cd mmdetection3d
bash set_up.sh
```
2. If your connection is unstable, some steps in the `.sh` file may fail to complete. In this case, it's recommended to follow the "Cam_017 Mono3d Env Setting" On Server guide and set up the environment manually, step by step.

## Data Preparation

### Kitti Format mono3d dataset
* Ensure the dataset follows KITTI conventions (e.g., images, calibration, and labels).
* Check if images are distorted and handle them using calibration parameters if needed.
* Update calibration parameters (intrinsic/extrinsic) as cam2img for pkl files.

After checking these notes about the data, you can simply go to custom_data_kitti.py and change the data paths to your own and run this code, also modify train_val_split if you want to chang the number of test and train batch, you can also modify number of classes from 3class to 5 class:

```python
if __name__ == '__main__':
    # Directory containing the files
    data_directory = r"{your raw data path}"
    kitti_directory = r"./data/kitti"
    train_val_split = 10
    num_classes = 4
```

Then run:
```bash
python tools/dataset_converters/custom_dataset_kitti.py
```

The text labels and pkl files should be made at kitti_directory location.


## Usage
### FCOS3d
#### Training
```bash
python tools/train.py --config /data8t_1/kimia/orginal_openmmlab/mmdetection3d/configs/fcos3d/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_4class.py
```
#### Fine-tuning
To fine tune the model, you should first download the weights from official mmdetection3d github: download.openmmlab.com

Then use this command:
```bash
python tools/train.py --config /data8t_1/kimia/orginal_openmmlab/mmdetection3d/configs/fcos3d/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_4class.py --resume ./fcos3d_r101_caffe_fpn_gn-head_dcn_2x8_1x_nus-mono3d_20210715_235813-4bed5239.pth --auto-scale-lr
```

#### Evaluation
```bash
python tools/test.py --config /data8t_1/kimia/orginal_openmmlab/mmdetection3d/configs/fcos3d/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_4class.py --checkpoint /data8t_1/kimia/orginal_openmmlab/mmdetection3d/checkpoints/all_cams/finetune/epoch_80.pth
```

#### Visualizing Prediction Results
We also provide visualization functions to show the monocular 3D detection results. Simply follow the documentation and use the `single-gpu testing` command. You only need to add the `--show` flag or specify `--show-dir` to store the visualization results. You also need to specify your task using `--task mono_det` for fcos3d.

### Config lists:
##### Configs for r18:
- `configs/fcos3d/object_head_configs/resnet_18/fcos3d_r18-pytorch-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-2.py`
- `configs/fcos3d/object_head_configs/resnet_18/fcos3d_r18-pytorch_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-1.py`
###### multiclass
- `configs/fcos3d/object_head_configs/resnet_18/fcos3d_r18-caffe_fpn_head-gn_8xb2-1x_nus-4class-mono3d.py`
- `configs/fcos3d/object_head_configs/resnet_18/fcos3d_r18-caffe_fpn_head-gn_8xb2-1x_nus-5class-mono3d.py`
##### Configs for r50
- `configs/fcos3d/object_head_configs/resnet_50/fcos3d_r50-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-1.py`
##### Configs for r101
###### Training from scratch 
- `configs/fcos3d/object_head_configs/resnet_101/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_fromscratch.py`  
###### multiclass
- `configs/fcos3d/object_head_configs/resnet_101/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_3class.py`   
- `configs/fcos3d/object_head_configs/resnet_101/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_4class.py`  
- `configs/fcos3d/object_head_configs/resnet_101/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_5class.py `   
###### data augmentation
- `configs/fcos3d/object_head_configs/data_augmentation/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d-augmentation-cropping.py`               
- `configs/fcos3d/object_head_configs/data_augmentation/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_nus-mono3d_MultiScaleConfig.py`
- `configs/fcos3d/object_head_configs/data_augmentation/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d-augmentation-flipping.py ` 
- `configs/fcos3d/object_head_configs/data_augmentation/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d-augmentation-rotation.py`         
- `configs/fcos3d/object_head_configs/data_augmentation/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d-augmentation-photometric-distortion.py `     


### CondLane
#### Training
```bash
python tools/train.py --config configs/fcos3d/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_lane_head_integrated.py
```
#### Testing
```bash
python tools/test.py --config configs/fcos3d/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_lane_head_integrated.py --checkpoint /home/farquleet.farhat.gondal/mmdetection3d/res_net_without_dcn_epoch_15_run2.pth
```
#### Visualizing Prediction Results
```bash
python -u ./lane_preds_visualization/condlane_vis_result_bk.py ./work_dirs_test/condlane_one_stage/runner_result.txt --outdir ./work_dirs_test/condlane_one_stage --workers '12'
```
#### config lists:
- `configs/fcos3d/lane_head_configs/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_lane_head_integrated.py `   
- `configs/fcos3d/lane_head_configs/fcos3d_r18-caffe_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_lane_head_integrated.py`

### TRL detection
#### Training
```bash
python tools/test.py --config configs/fcos3d/fcos3d_r18-caffe_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-1_with_yolox_head.py
```
#### Testing And Visualizing Prediction Results
```bash
python tools/test.py --config configs/fcos3d/fcos3d_r18-caffe_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-1_with_yolox_head.py --checkpoint /home/farquleet.farhat.gondal/mmdetection3d/res_net_without_dcn_epoch_15_run2.pth
```

#### Config lists:
- `configs/fcos3d/TRL_head_configs/fcos3d_r101-caffe-dcn_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_with_yolox_head.py `
- `configs/fcos3d/TRL_head_configs/fcos3d_r18-caffe_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-1_with_yolox_head.py`

### 3 headed integerated model
For our base camera model, we have decided to merge all the models together. We are going to use the fcos3d base model ( mmdetection) as our base, and add CondLane head and YOLOX head for lane-line detections and traffic light detections

#### Training
```bash
python tools/test.py --config http://fcos3d_r18-pytorch_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_MultiHead.py --resume ./fcos3d_r101_caffe_fpn_gn-head_dcn_2x8_1x_nus-mono3d_20210715_235813-4bed5239.pth --auto-scale-lr
```
#### Testing
```bash
ptrhon tools/test.py --config configs/fcos3d/integrated_configs/fcos3d_r18-pytorch_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_MultiHead.py --checkpoint /SoftwareMotion/swmotion-user-data/kimia.kamiyab/updated_env_1/mmdetection3d/work_dirs_joint_training/epoch_45.pth
```

#### Visualizing Prediction Results
```bash
python tools/test.py --config configs/fcos3d/integrated_configs/fcos3d_r18-pytorch_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_MultiHead.py --checkpoint /SoftwareMotion/swmotion-user-data/kimia.kamiyab/updated_env_1/mmdetection3d/work_dirs_joint_training/epoch_45.pth --show-dir outs --task "joint_mono"
```

#### Config lists:
- `configs/fcos3d/integrated_configs/fcos3d_r18-pytorch_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_MultiHead.py`
- `configs/fcos3d/integrated_configs/fcos3d_r18-pytorch_fpn_head-gn_8xb2-1x_kitti-mono3d_v-4-0_MultiHead_5class.py`