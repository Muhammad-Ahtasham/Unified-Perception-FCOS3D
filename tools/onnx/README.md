### - Convert the model into ONNX:
Use This command to export your model into ONNX, note that you'll need to replace your checkpoint and config in this file as well.
```bash
python tools/onnx/onnx_export_main.py
```
### - Evaluate  and Visualize ONNX pipeline for FCOS3d:
first get the outputs for each sample by onnx pipeline:
```bash
python tools/onnx/FCOS3d_onnx_pipeline.py
```
Then try this command for evaluation:
```bash
python tools/onnx/FCOS3d_onnx_evaluation_metrics.py
```
And this one for visualization:
```bash
python tools/onnx/utils/FCOS3d_torch_onnx_visualization.py
```
### - Evaluate ONNX pipeline for TRL:
```bash
python tools/onnx/onnx_tlr_eval.py
```
### - Evaluate ONNX pipeline for CondLane:
refer to this folder:
`/SoftwareMotion/swmotion-user-data/kimia.kamiyab/main/mmdetection3d/tools/onnx/Condlane_onnx_metrics_computation`
