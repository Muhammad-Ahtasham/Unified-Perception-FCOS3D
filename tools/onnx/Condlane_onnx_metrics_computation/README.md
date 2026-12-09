### - To run inference on ONNX model and postprocess outputs:
1. Put the onnx model in `./onnx_models` dir
2. Open `config.yaml` and update 'path_onnx'
3. Put the `ground_truth.txt` file in `./eval_files` dir
4. Run `./src/inference_on_onnx.py`

### - To plot postprocessed results on the images for visualization:
1. Open `visualize_onnx_results.py` and update test images dir path
2. Run `visualize_onnx_results.py`
3. A new directory `frames_output_{some_random_nums}` will be created which will contain all the visual outputs by the onnx model

### - To compute performance metrics for ONNX model (Inference + Postprocessing + Evaluation):
1. Put the onnx model in `./onnx_models` dir
2. Open `config.yaml` and update 'path_onnx'
3. Set gt and pred paths in `./src/inference_on_onnx.py` in lines 19 and 20
4. Set `img_prefix` path in `./src/compute_metrics.py` in line 760
5. Set `img_prefix` path in `./src/compute_metrics.py` in line 35
3. Put the `ground_truth.txt` file in `./eval_files` dir
4. Run `main.py`