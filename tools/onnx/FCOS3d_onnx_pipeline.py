import os
import numpy as np
import cv2
from mmengine import Config, load, track_iter_progress
import argparse
from typing import Iterator, List, Dict, Any, Optional, Tuple, Union, Sequence, Type, Callable
import onnxruntime
import functools
from mmcv.ops import nms_rotated
from mmengine.config import ConfigDict
from mmengine.structures import InstanceData
import torch
from torch import Tensor
from mmengine.registry import Registry
from mmengine.registry import TASK_UTILS as MMENGINE_TASK_UTILS
from abc import ABCMeta, abstractmethod
from inspect import getfullargspec
import pprint

# ------------------------------------- input & output dirs -------------------------------

ONNX_COMPATIBLE_CONFIG_PATH = '/SoftwareMotion/swmotion-user-data/mahsa.nadafi.ghahnavieh/mmdetection3d/configs/fcos3d/object_head_configs/resnet_18/fcos3d_r18-caffe_fpn_head-gn_8xb2-1x_nus-mono3d.py'
DEFAULT_KITTI_GT_PKL = '/SoftwareMotion/swmotion-user-data/mahsa.nadafi.ghahnavieh/mmdetection3d/data/kitti-nus/nuscenes_infos_val_mini_kittiformat.pkl'
DEFAULT_DATA_ROOT = './'
ONNX_MODEL_PATH = '/SoftwareMotion/camera-data/farquleet/fusion_model/onnx/multihead_fusion_tlr_fixed.onnx'
DEFAULT_ONNX_RAW_PREDS_DIR = './tools/onnx/results/raw_output-nuscenes_mini/onnx_raw_predictions'
DEFAULT_ONNX_OUTPUT_TXT_FILE = './tools/onnx/results/nuscenes_mini/epoch_80_no_DCN_ONNX_full_output.txt'
DEFAULT_ONNX_OUTPUT_TXT_FILE_STRUCTURAL = './tools/onnx/results/nuscenes_mini/epoch_80_no_DCN_ONNX_full_output_structural.txt'

# ------------------------------------- some dependecies -------------------------------

TASK_UTILS = Registry(
    'task util', parent=MMENGINE_TASK_UTILS, locations=['mmdet3d.models'])
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
CLASS_NAMES = ['car', 'truck', 'trailer', 'bus', 'construction_vehicle', 'bicycle', 'motorcycle', 'pedestrian', 'traffic_cone', 'barrier']

# ------------------------------------- process test raw outputs for saving -------------------------------

def process_raw_outputs_for_saving(raw_outputs_list: List[Optional[List[Optional[torch.Tensor]]]]) -> Dict[
    str, Optional[List[Optional[np.ndarray]]]]:
    """Converts the list of lists of tensors (on CPU) to a dictionary of lists of numpy arrays."""
    keys = ['cls_scores', 'bbox_preds', 'dir_cls_preds', 'attr_preds', 'centernesses']
    data_to_save = {}

    for i, key in enumerate(keys):
        if i < len(raw_outputs_list) and raw_outputs_list[i] is not None:
            processed_list = []
            for tensor in raw_outputs_list[i]:
                if isinstance(tensor, torch.Tensor):
                    processed_list.append(tensor.cpu().numpy())  # Already on CPU from inference_fcos_raw
                elif isinstance(tensor, np.ndarray):
                    processed_list.append(tensor)
                elif tensor is None:
                    processed_list.append(None)
                else:
                    # Should not happen if inference_fcos_raw works correctly
                    print(f"Warning: Unexpected item type ({type(tensor)}) in raw_outputs for {key}. Saving as None.")
                    processed_list.append(None)
            data_to_save[key] = processed_list
        else:
            # If the output type list itself is missing or None
            data_to_save[key] = None

    return data_to_save


# ------------------------------------- preprocess for onnx -------------------------------
def preprocess_fcos_for_onnx(img_path: str,
                             cam_intrinsics: np.ndarray,
                             model_cfg: Config,
                             target_height: int,
                             target_width: int
                             ) -> Optional[Dict[str, Any]]:
    if not os.path.exists(img_path):
        return None
    img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    img_bgr = cv2.resize(img_bgr, (1600, 896), interpolation=cv2.INTER_CUBIC)
    if img_bgr is None:
        return None
    original_shape_hw = img_bgr.shape[:2]
    if cam_intrinsics.shape == (4, 4):
        cam2img = cam_intrinsics
    else:
        return None
    img_to_process_bgr = img_bgr
    current_img_shape_hw = original_shape_hw
    try:
        preprocessor_cfg = model_cfg.model.data_preprocessor
        mean_bgr = np.array(preprocessor_cfg.mean, dtype=np.float32)
        std_bgr = np.array(preprocessor_cfg.std, dtype=np.float32)
        pad_size_divisor = preprocessor_cfg.get('pad_size_divisor', 32)
    except AttributeError as e:
        return None
    img_normalized_bgr = (img_to_process_bgr.astype(np.float32) - mean_bgr) / std_bgr
    img_chw = np.transpose(img_normalized_bgr, (2, 0, 1))
    h, w = img_chw.shape[-2:]
    pad_h = (pad_size_divisor - h % pad_size_divisor) % pad_size_divisor
    pad_w = (pad_size_divisor - w % pad_size_divisor) % pad_size_divisor
    if pad_h > 0 or pad_w > 0:
        img_padded_chw = np.pad(img_chw, ((0, 0), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0)
    else:
        img_padded_chw = img_chw
    final_input_tensor_np = np.expand_dims(img_padded_chw, axis=0).astype(np.float32)
    img_meta = {
        'img_path': img_path,
        'cam2img': cam2img.astype(np.float32),
        'ori_shape': original_shape_hw,
        'img_shape': current_img_shape_hw,
        'scale_factor': (1.0, 1.0),
        'pad_shape': final_input_tensor_np.shape[-2:],
        'batch_input_shape': final_input_tensor_np.shape[-2:],
        'box_type_3d': CameraInstance3DBoxes,
    }
    return {'onnx_input': final_input_tensor_np, 'img_meta': img_meta}


# ------------------------------------- array_converter -------------------------------
TemplateArrayType = Union[np.ndarray, torch.Tensor, list, tuple, int, float]


def array_converter(to_torch: bool = True,
                    apply_to: Tuple[str, ...] = tuple(),
                    template_arg_name_: Optional[str] = None,
                    recover: bool = True) -> Callable:
    """Wrapper function for data-type agnostic processing.

    First converts input arrays to PyTorch tensors or NumPy arrays for middle
    calculation, then convert output to original data-type if `recover=True`.

    Args:
        to_torch (bool): Whether to convert to PyTorch tensors for middle
            calculation. Defaults to True.
        apply_to (Tuple[str]): The arguments to which we apply data-type
            conversion. Defaults to an empty tuple.
        template_arg_name_ (str, optional): Argument serving as the template
            (return arrays should have the same dtype and device as the
            template). Defaults to None. If None, we will use the first
            argument in `apply_to` as the template argument.
        recover (bool): Whether or not to recover the wrapped function outputs
            to the `template_arg_name_` type. Defaults to True.

    Raises:
        ValueError: When template_arg_name_ is not among all args, or when
            apply_to contains an arg which is not among all args, a ValueError
            will be raised. When the template argument or an argument to
            convert is a list or tuple, and cannot be converted to a NumPy
            array, a ValueError will be raised.
        TypeError: When the type of the template argument or an argument to
            convert does not belong to the above range, or the contents of such
            an list-or-tuple-type argument do not share the same data type, a
            TypeError will be raised.
    """

    def array_converter_wrapper(func):
        """Outer wrapper for the function."""

        @functools.wraps(func)
        def new_func(*args, **kwargs):
            """Inner wrapper for the arguments."""
            if len(apply_to) == 0:
                return func(*args, **kwargs)

            func_name = func.__name__

            arg_spec = getfullargspec(func)

            arg_names = arg_spec.args
            arg_num = len(arg_names)
            default_arg_values = arg_spec.defaults
            if default_arg_values is None:
                default_arg_values = []
            no_default_arg_num = len(arg_names) - len(default_arg_values)

            kwonly_arg_names = arg_spec.kwonlyargs
            kwonly_default_arg_values = arg_spec.kwonlydefaults
            if kwonly_default_arg_values is None:
                kwonly_default_arg_values = {}

            all_arg_names = arg_names + kwonly_arg_names

            # in case there are args in the form of *args
            if len(args) > arg_num:
                named_args = args[:arg_num]
                nameless_args = args[arg_num:]
            else:
                named_args = args
                nameless_args = []

            # template argument data type is used for all array-like arguments
            if template_arg_name_ is None:
                template_arg_name = apply_to[0]
            else:
                template_arg_name = template_arg_name_

            if template_arg_name not in all_arg_names:
                raise ValueError(f'{template_arg_name} is not among the '
                                 f'argument list of function {func_name}')

            # inspect apply_to
            for arg_to_apply in apply_to:
                if arg_to_apply not in all_arg_names:
                    raise ValueError(
                        f'{arg_to_apply} is not an argument of {func_name}')

            new_args = []
            new_kwargs = {}

            converter = ArrayConverter()
            target_type = torch.Tensor if to_torch else np.ndarray

            # non-keyword arguments
            for i, arg_value in enumerate(named_args):
                if arg_names[i] in apply_to:
                    new_args.append(
                        converter.convert(
                            input_array=arg_value, target_type=target_type))
                else:
                    new_args.append(arg_value)

                if arg_names[i] == template_arg_name:
                    template_arg_value = arg_value

            kwonly_default_arg_values.update(kwargs)
            kwargs = kwonly_default_arg_values

            # keyword arguments and non-keyword arguments using default value
            for i in range(len(named_args), len(all_arg_names)):
                arg_name = all_arg_names[i]
                if arg_name in kwargs:
                    if arg_name in apply_to:
                        new_kwargs[arg_name] = converter.convert(
                            input_array=kwargs[arg_name],
                            target_type=target_type)
                    else:
                        new_kwargs[arg_name] = kwargs[arg_name]
                else:
                    default_value = default_arg_values[i - no_default_arg_num]
                    if arg_name in apply_to:
                        new_kwargs[arg_name] = converter.convert(
                            input_array=default_value, target_type=target_type)
                    else:
                        new_kwargs[arg_name] = default_value
                if arg_name == template_arg_name:
                    template_arg_value = kwargs[arg_name]

            # add nameless args provided by *args (if exists)
            new_args += nameless_args

            return_values = func(*new_args, **new_kwargs)
            converter.set_template(template_arg_value)

            def recursive_recover(input_data):
                if isinstance(input_data, (tuple, list)):
                    new_data = []
                    for item in input_data:
                        new_data.append(recursive_recover(item))
                    return tuple(new_data) if isinstance(input_data,
                                                         tuple) else new_data
                elif isinstance(input_data, dict):
                    new_data = {}
                    for k, v in input_data.items():
                        new_data[k] = recursive_recover(v)
                    return new_data
                elif isinstance(input_data, (torch.Tensor, np.ndarray)):
                    return converter.recover(input_data)
                else:
                    return input_data

            if recover:
                return recursive_recover(return_values)
            else:
                return return_values

        return new_func

    return array_converter_wrapper


class ArrayConverter:
    """Utility class for data-type agnostic processing.

    Args:
        template_array (np.ndarray or torch.Tensor or list or tuple or int or
            float, optional): Template array. Defaults to None.
    """
    SUPPORTED_NON_ARRAY_TYPES = (int, float, np.int8, np.int16, np.int32,
                                 np.int64, np.uint8, np.uint16, np.uint32,
                                 np.uint64, np.float16, np.float32, np.float64)

    def __init__(self,
                 template_array: Optional[TemplateArrayType] = None) -> None:
        if template_array is not None:
            self.set_template(template_array)

    def set_template(self, array: TemplateArrayType) -> None:
        """Set template array.

        Args:
            array (np.ndarray or torch.Tensor or list or tuple or int or
                float): Template array.

        Raises:
            ValueError: If input is list or tuple and cannot be converted to a
                NumPy array, a ValueError is raised.
            TypeError: If input type does not belong to the above range, or the
                contents of a list or tuple do not share the same data type, a
                TypeError is raised.
        """
        self.array_type = type(array)
        self.is_num = False
        self.device = 'cpu'

        if isinstance(array, np.ndarray):
            self.dtype = array.dtype
        elif isinstance(array, torch.Tensor):
            self.dtype = array.dtype
            self.device = array.device
        elif isinstance(array, (list, tuple)):
            try:
                array = np.array(array)
                if array.dtype not in self.SUPPORTED_NON_ARRAY_TYPES:
                    raise TypeError
                self.dtype = array.dtype
            except (ValueError, TypeError):
                print('The following list cannot be converted to a numpy '
                      f'array of supported dtype:\n{array}')
                raise
        elif isinstance(array, (int, float)):
            self.array_type = np.ndarray
            self.is_num = True
            self.dtype = np.dtype(type(array))
        else:
            raise TypeError(
                f'Template type {self.array_type} is not supported.')

    def convert(
            self,
            input_array: TemplateArrayType,
            target_type: Optional[Type] = None,
            target_array: Optional[Union[np.ndarray, torch.Tensor]] = None
    ) -> Union[np.ndarray, torch.Tensor]:
        """Convert input array to target data type.

        Args:
            input_array (np.ndarray or torch.Tensor or list or tuple or int or
                float): Input array.
            target_type (Type, optional): Type to which input array is
                converted. It should be `np.ndarray` or `torch.Tensor`.
                Defaults to None.
            target_array (np.ndarray or torch.Tensor, optional): Template array
                to which input array is converted. Defaults to None.

        Raises:
            ValueError: If input is list or tuple and cannot be converted to a
                NumPy array, a ValueError is raised.
            TypeError: If input type does not belong to the above range, or the
                contents of a list or tuple do not share the same data type, a
                TypeError is raised.

        Returns:
            np.ndarray or torch.Tensor: The converted array.
        """
        if isinstance(input_array, (list, tuple)):
            try:
                input_array = np.array(input_array)
                if input_array.dtype not in self.SUPPORTED_NON_ARRAY_TYPES:
                    raise TypeError
            except (ValueError, TypeError):
                print('The input cannot be converted to a single-type numpy '
                      f'array:\n{input_array}')
                raise
        elif isinstance(input_array, self.SUPPORTED_NON_ARRAY_TYPES):
            input_array = np.array(input_array)
        array_type = type(input_array)
        assert target_type is not None or target_array is not None, \
            'must specify a target'
        if target_type is not None:
            assert target_type in (np.ndarray, torch.Tensor), \
                'invalid target type'
            if target_type == array_type:
                return input_array
            elif target_type == np.ndarray:
                # default dtype is float32
                converted_array = input_array.cpu().numpy().astype(np.float32)
            else:
                # default dtype is float32, device is 'cpu'
                converted_array = torch.tensor(
                    input_array, dtype=torch.float32)
        else:
            assert isinstance(target_array, (np.ndarray, torch.Tensor)), \
                'invalid target array type'
            if isinstance(target_array, array_type):
                return input_array
            elif isinstance(target_array, np.ndarray):
                converted_array = input_array.cpu().numpy().astype(
                    target_array.dtype)
            else:
                converted_array = target_array.new_tensor(input_array)
        return converted_array

    def recover(
            self, input_array: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor, int, float]:
        """Recover input type to original array type.

        Args:
            input_array (np.ndarray or torch.Tensor): Input array.

        Returns:
            np.ndarray or torch.Tensor or int or float: Converted array.
        """
        assert isinstance(input_array, (np.ndarray, torch.Tensor)), \
            'invalid input array type'
        if isinstance(input_array, self.array_type):
            return input_array
        elif isinstance(input_array, torch.Tensor):
            converted_array = input_array.cpu().numpy().astype(self.dtype)
        else:
            converted_array = torch.tensor(
                input_array, dtype=self.dtype, device=self.device)
        if self.is_num:
            converted_array = converted_array.item()
        return converted_array


@array_converter(apply_to=('val',))
def limit_period(val: Union[np.ndarray, Tensor],
                 offset: float = 0.5,
                 period: float = np.pi) -> Union[np.ndarray, Tensor]:
    """Limit the value into a period for periodic function.

    Args:
        val (np.ndarray or Tensor): The value to be converted.
        offset (float): Offset to set the value range. Defaults to 0.5.
        period (float): Period of the value. Defaults to np.pi.

    Returns:
        np.ndarray or Tensor: Value in the range of
        [-offset * period, (1-offset) * period].
    """
    limited_val = val - torch.floor(val / period + offset) * period
    return limited_val


# ------------------------------------- FCOS3DBBoxCoder -------------------------------

class BaseBBoxCoder(metaclass=ABCMeta):
    """Base bounding box coder.

    Args:
        use_box_type (bool): Whether to warp decoded boxes with the
            box type data structure. Defaults to False.
    """

    # The size of the last of dimension of the encoded tensor.
    encode_size = 10

    def __init__(self, use_box_type: bool = False, **kwargs):
        self.use_box_type = use_box_type

    @abstractmethod
    def encode(self, bboxes, gt_bboxes):
        """Encode deltas between bboxes and ground truth boxes."""

    @abstractmethod
    def decode(self, bboxes, bboxes_pred):
        """Decode the predicted bboxes according to prediction and base
        boxes."""


@TASK_UTILS.register_module()
class FCOS3DBBoxCoder(BaseBBoxCoder):
    """Bounding box coder for FCOS3D.

    Args:
        base_depths (tuple[tuple[float]]): Depth references for decode box
            depth. Defaults to None.
        base_dims (tuple[tuple[float]]): Dimension references for decode box
            dimension. Defaults to None.
        code_size (int): The dimension of boxes to be encoded. Defaults to 7.
        norm_on_bbox (bool): Whether to apply normalization on the bounding
            box 2D attributes. Defaults to True.
    """

    def __init__(self,
                 base_depths: Optional[Tuple[Tuple[float]]] = None,
                 base_dims: Optional[Tuple[Tuple[float]]] = None,
                 code_size: int = 7,
                 norm_on_bbox: bool = True) -> None:
        super(FCOS3DBBoxCoder, self).__init__()
        self.base_depths = base_depths
        self.base_dims = base_dims
        self.bbox_code_size = code_size
        self.norm_on_bbox = norm_on_bbox

    def encode(self, gt_bboxes_3d, gt_labels_3d, gt_bboxes, gt_labels):
        # TODO: refactor the encoder in the FCOS3D and PGD head
        pass

    def decode(self,
               bbox: Tensor,
               scale: tuple,
               stride: int,
               training: bool,
               cls_score: Optional[Tensor] = None) -> Tensor:
        """Decode regressed results into 3D predictions.

        Note that offsets are not transformed to the projected 3D centers.

        Args:
            bbox (torch.Tensor): Raw bounding box predictions in shape
                [N, C, H, W].
            scale (tuple[`Scale`]): Learnable scale parameters.
            stride (int): Stride for a specific feature level.
            training (bool): Whether the decoding is in the training
                procedure.
            cls_score (torch.Tensor): Classification score map for deciding
                which base depth or dim is used. Defaults to None.

        Returns:
            torch.Tensor: Decoded boxes.
        """
        # scale the bbox of different level
        # only apply to offset, depth and size prediction
        scale_offset, scale_depth, scale_size = scale[0:3]

        clone_bbox = bbox.clone()
        bbox[:, :2] = scale_offset(clone_bbox[:, :2]).float()
        bbox[:, 2] = scale_depth(clone_bbox[:, 2]).float()
        bbox[:, 3:6] = scale_size(clone_bbox[:, 3:6]).float()

        if self.base_depths is None:
            bbox[:, 2] = bbox[:, 2].exp()
        elif len(self.base_depths) == 1:  # only single prior
            mean = self.base_depths[0][0]
            std = self.base_depths[0][1]
            bbox[:, 2] = mean + bbox.clone()[:, 2] * std
        else:  # multi-class priors
            assert len(self.base_depths) == cls_score.shape[1], \
                'The number of multi-class depth priors should be equal to ' \
                'the number of categories.'
            indices = cls_score.max(dim=1)[1]
            depth_priors = cls_score.new_tensor(
                self.base_depths)[indices, :].permute(0, 3, 1, 2)
            mean = depth_priors[:, 0]
            std = depth_priors[:, 1]
            bbox[:, 2] = mean + bbox.clone()[:, 2] * std

        bbox[:, 3:6] = bbox[:, 3:6].exp()
        if self.base_dims is not None:
            assert len(self.base_dims) == cls_score.shape[1], \
                'The number of anchor sizes should be equal to the number ' \
                'of categories.'
            indices = cls_score.max(dim=1)[1]
            size_priors = cls_score.new_tensor(
                self.base_dims)[indices, :].permute(0, 3, 1, 2)
            bbox[:, 3:6] = size_priors * bbox.clone()[:, 3:6]

        assert self.norm_on_bbox is True, 'Setting norm_on_bbox to False ' \
                                          'has not been thoroughly tested for FCOS3D.'
        if self.norm_on_bbox:
            if not training:
                # Note that this line is conducted only when testing
                bbox[:, :2] *= stride

        return bbox

    @staticmethod
    def decode_yaw(bbox: Tensor, centers2d: Tensor, dir_cls: Tensor,
                   dir_offset: float, cam2img: Tensor) -> Tensor:
        """Decode yaw angle and change it from local to global.i.

        Args:
            bbox (torch.Tensor): Bounding box predictions in shape
                [N, C] with yaws to be decoded.
            centers2d (torch.Tensor): Projected 3D-center on the image planes
                corresponding to the box predictions.
            dir_cls (torch.Tensor): Predicted direction classes.
            dir_offset (float): Direction offset before dividing all the
                directions into several classes.
            cam2img (torch.Tensor): Camera intrinsic matrix in shape [4, 4].

        Returns:
            torch.Tensor: Bounding boxes with decoded yaws.
        """
        if bbox.shape[0] > 0:
            dir_rot = limit_period(bbox[..., 6] - dir_offset, 0, np.pi)
            bbox[..., 6] = \
                dir_rot + dir_offset + np.pi * dir_cls.to(bbox.dtype)

        bbox[:, 6] = torch.atan2(centers2d[:, 0] - cam2img[0, 2],
                                 cam2img[0, 0]) + bbox[:, 6]

        return bbox


# ------------------------------------- BasePoints -------------------------------
class BasePoints:
    """Base class for Points.

    Args:
        tensor (Tensor or np.ndarray or Sequence[Sequence[float]]): The points
            data with shape (N, points_dim).
        points_dim (int): Integer indicating the dimension of a point. Each row
            is (x, y, z, ...). Defaults to 3.
        attribute_dims (dict, optional): Dictionary to indicate the meaning of
            extra dimension. Defaults to None.

    Attributes:
        tensor (Tensor): Float matrix with shape (N, points_dim).
        points_dim (int): Integer indicating the dimension of a point. Each row
            is (x, y, z, ...).
        attribute_dims (dict, optional): Dictionary to indicate the meaning of
            extra dimension. Defaults to None.
        rotation_axis (int): Default rotation axis for points rotation.
    """

    def __init__(self,
                 tensor: Union[Tensor, np.ndarray, Sequence[Sequence[float]]],
                 points_dim: int = 3,
                 attribute_dims: Optional[dict] = None) -> None:
        if isinstance(tensor, Tensor):
            device = tensor.device
        else:
            device = torch.device('cpu')
        tensor = torch.as_tensor(tensor, dtype=torch.float32, device=device)
        if tensor.numel() == 0:
            # Use reshape, so we don't end up creating a new tensor that does
            # not depend on the inputs (and consequently confuses jit)
            tensor = tensor.reshape((-1, points_dim))
        assert tensor.dim() == 2 and tensor.size(-1) == points_dim, \
            ('The points dimension must be 2 and the length of the last '
             f'dimension must be {points_dim}, but got points with shape '
             f'{tensor.shape}.')

        self.tensor = tensor.clone()
        self.points_dim = points_dim
        self.attribute_dims = attribute_dims
        self.rotation_axis = 0

    @property
    def coord(self) -> Tensor:
        """Tensor: Coordinates of each point in shape (N, 3)."""
        return self.tensor[:, :3]

    @coord.setter
    def coord(self, tensor: Union[Tensor, np.ndarray]) -> None:
        """Set the coordinates of each point.

        Args:
            tensor (Tensor or np.ndarray): Coordinates of each point with shape
                (N, 3).
        """
        try:
            tensor = tensor.reshape(self.shape[0], 3)
        except (RuntimeError, ValueError):  # for torch.Tensor and np.ndarray
            raise ValueError(f'got unexpected shape {tensor.shape}')
        if not isinstance(tensor, Tensor):
            tensor = self.tensor.new_tensor(tensor)
        self.tensor[:, :3] = tensor

    @property
    def height(self) -> Union[Tensor, None]:
        """Tensor or None: Returns a vector with height of each point in shape
        (N, )."""
        if self.attribute_dims is not None and \
                'height' in self.attribute_dims.keys():
            return self.tensor[:, self.attribute_dims['height']]
        else:
            return None

    @height.setter
    def height(self, tensor: Union[Tensor, np.ndarray]) -> None:
        """Set the height of each point.

        Args:
            tensor (Tensor or np.ndarray): Height of each point with shape
                (N, ).
        """
        try:
            tensor = tensor.reshape(self.shape[0])
        except (RuntimeError, ValueError):  # for torch.Tensor and np.ndarray
            raise ValueError(f'got unexpected shape {tensor.shape}')
        if not isinstance(tensor, Tensor):
            tensor = self.tensor.new_tensor(tensor)
        if self.attribute_dims is not None and \
                'height' in self.attribute_dims.keys():
            self.tensor[:, self.attribute_dims['height']] = tensor
        else:
            # add height attribute
            if self.attribute_dims is None:
                self.attribute_dims = dict()
            attr_dim = self.shape[1]
            self.tensor = torch.cat([self.tensor, tensor.unsqueeze(1)], dim=1)
            self.attribute_dims.update(dict(height=attr_dim))
            self.points_dim += 1

    @property
    def color(self) -> Union[Tensor, None]:
        """Tensor or None: Returns a vector with color of each point in shape
        (N, 3)."""
        if self.attribute_dims is not None and \
                'color' in self.attribute_dims.keys():
            return self.tensor[:, self.attribute_dims['color']]
        else:
            return None

    @color.setter
    def color(self, tensor: Union[Tensor, np.ndarray]) -> None:
        """Set the color of each point.

        Args:
            tensor (Tensor or np.ndarray): Color of each point with shape
                (N, 3).
        """
        try:
            tensor = tensor.reshape(self.shape[0], 3)
        except (RuntimeError, ValueError):  # for torch.Tensor and np.ndarray
            raise ValueError(f'got unexpected shape {tensor.shape}')
        if tensor.max() >= 256 or tensor.min() < 0:
            warnings.warn('point got color value beyond [0, 255]')
        if not isinstance(tensor, Tensor):
            tensor = self.tensor.new_tensor(tensor)
        if self.attribute_dims is not None and \
                'color' in self.attribute_dims.keys():
            self.tensor[:, self.attribute_dims['color']] = tensor
        else:
            # add color attribute
            if self.attribute_dims is None:
                self.attribute_dims = dict()
            attr_dim = self.shape[1]
            self.tensor = torch.cat([self.tensor, tensor], dim=1)
            self.attribute_dims.update(
                dict(color=[attr_dim, attr_dim + 1, attr_dim + 2]))
            self.points_dim += 3

    @property
    def shape(self) -> torch.Size:
        """torch.Size: Shape of points."""
        return self.tensor.shape

    def shuffle(self) -> Tensor:
        """Shuffle the points.

        Returns:
            Tensor: The shuffled index.
        """
        idx = torch.randperm(self.__len__(), device=self.tensor.device)
        self.tensor = self.tensor[idx]
        return idx

    def rotate(self,
               rotation: Union[Tensor, np.ndarray, float],
               axis: Optional[int] = None) -> Tensor:
        """Rotate points with the given rotation matrix or angle.

        Args:
            rotation (Tensor or np.ndarray or float): Rotation matrix or angle.
            axis (int, optional): Axis to rotate at. Defaults to None.

        Returns:
            Tensor: Rotation matrix.
        """
        if not isinstance(rotation, Tensor):
            rotation = self.tensor.new_tensor(rotation)
        assert rotation.shape == torch.Size([3, 3]) or rotation.numel() == 1, \
            f'invalid rotation shape {rotation.shape}'

        if axis is None:
            axis = self.rotation_axis

        if rotation.numel() == 1:
            rotated_points, rot_mat_T = rotation_3d_in_axis(
                self.tensor[:, :3][None], rotation, axis=axis, return_mat=True)
            self.tensor[:, :3] = rotated_points.squeeze(0)
            rot_mat_T = rot_mat_T.squeeze(0)
        else:
            # rotation.numel() == 9
            self.tensor[:, :3] = self.tensor[:, :3] @ rotation
            rot_mat_T = rotation

        return rot_mat_T

    @abstractmethod
    def flip(self, bev_direction: str = 'horizontal') -> None:
        """Flip the points along given BEV direction.

        Args:
            bev_direction (str): Flip direction (horizontal or vertical).
                Defaults to 'horizontal'.
        """
        pass

    def translate(self, trans_vector: Union[Tensor, np.ndarray]) -> None:
        """Translate points with the given translation vector.

        Args:
            trans_vector (Tensor or np.ndarray): Translation vector of size 3
                or nx3.
        """
        if not isinstance(trans_vector, Tensor):
            trans_vector = self.tensor.new_tensor(trans_vector)
        trans_vector = trans_vector.squeeze(0)
        if trans_vector.dim() == 1:
            assert trans_vector.shape[0] == 3
        elif trans_vector.dim() == 2:
            assert trans_vector.shape[0] == self.tensor.shape[0] and \
                   trans_vector.shape[1] == 3
        else:
            raise NotImplementedError(
                f'Unsupported translation vector of shape {trans_vector.shape}'
            )
        self.tensor[:, :3] += trans_vector

    def in_range_3d(
            self, point_range: Union[Tensor, np.ndarray,
            Sequence[float]]) -> Tensor:
        """Check whether the points are in the given range.

        Args:
            point_range (Tensor or np.ndarray or Sequence[float]): The range of
                point (x_min, y_min, z_min, x_max, y_max, z_max).

        Note:
            In the original implementation of SECOND, checking whether a box in
            the range checks whether the points are in a convex polygon, we try
            to reduce the burden for simpler cases.

        Returns:
            Tensor: A binary vector indicating whether each point is inside the
            reference range.
        """
        in_range_flags = ((self.tensor[:, 0] > point_range[0])
                          & (self.tensor[:, 1] > point_range[1])
                          & (self.tensor[:, 2] > point_range[2])
                          & (self.tensor[:, 0] < point_range[3])
                          & (self.tensor[:, 1] < point_range[4])
                          & (self.tensor[:, 2] < point_range[5]))
        return in_range_flags

    @property
    def bev(self) -> Tensor:
        """Tensor: BEV of the points in shape (N, 2)."""
        return self.tensor[:, [0, 1]]

    def in_range_bev(
            self, point_range: Union[Tensor, np.ndarray,
            Sequence[float]]) -> Tensor:
        """Check whether the points are in the given range.

        Args:
            point_range (Tensor or np.ndarray or Sequence[float]): The range of
                point in order of (x_min, y_min, x_max, y_max).

        Returns:
            Tensor: A binary vector indicating whether each point is inside the
            reference range.
        """
        in_range_flags = ((self.bev[:, 0] > point_range[0])
                          & (self.bev[:, 1] > point_range[1])
                          & (self.bev[:, 0] < point_range[2])
                          & (self.bev[:, 1] < point_range[3]))
        return in_range_flags

    @abstractmethod
    def convert_to(self,
                   dst: int,
                   rt_mat: Optional[Union[Tensor,
                   np.ndarray]] = None) -> 'BasePoints':
        """Convert self to ``dst`` mode.

        Args:
            dst (int): The target Point mode.
            rt_mat (Tensor or np.ndarray, optional): The rotation and
                translation matrix between different coordinates.
                Defaults to None. The conversion from ``src`` coordinates to
                ``dst`` coordinates usually comes along the change of sensors,
                e.g., from camera to LiDAR. This requires a transformation
                matrix.

        Returns:
            :obj:`BasePoints`: The converted point of the same type in the
            ``dst`` mode.
        """
        pass

    def scale(self, scale_factor: float) -> None:
        """Scale the points with horizontal and vertical scaling factors.

        Args:
            scale_factors (float): Scale factors to scale the points.
        """
        self.tensor[:, :3] *= scale_factor

    def __getitem__(
            self, item: Union[int, tuple, slice, np.ndarray,
            Tensor]) -> 'BasePoints':
        """
        Args:
            item (int or tuple or slice or np.ndarray or Tensor): Index of
                points.

        Note:
            The following usage are allowed:

            1. `new_points = points[3]`: Return a `Points` that contains only
               one point.
            2. `new_points = points[2:10]`: Return a slice of points.
            3. `new_points = points[vector]`: Whether vector is a
               torch.BoolTensor with `length = len(points)`. Nonzero elements
               in the vector will be selected.
            4. `new_points = points[3:11, vector]`: Return a slice of points
               and attribute dims.
            5. `new_points = points[4:12, 2]`: Return a slice of points with
               single attribute.

            Note that the returned Points might share storage with this Points,
            subject to PyTorch's indexing semantics.

        Returns:
            :obj:`BasePoints`: A new object of :class:`BasePoints` after
            indexing.
        """
        original_type = type(self)
        if isinstance(item, int):
            return original_type(
                self.tensor[item].view(1, -1),
                points_dim=self.points_dim,
                attribute_dims=self.attribute_dims)
        elif isinstance(item, tuple) and len(item) == 2:
            if isinstance(item[1], slice):
                start = 0 if item[1].start is None else item[1].start
                stop = self.tensor.shape[1] \
                    if item[1].stop is None else item[1].stop
                step = 1 if item[1].step is None else item[1].step
                item = list(item)
                item[1] = list(range(start, stop, step))
                item = tuple(item)
            elif isinstance(item[1], int):
                item = list(item)
                item[1] = [item[1]]
                item = tuple(item)
            p = self.tensor[item[0], item[1]]

            keep_dims = list(
                set(item[1]).intersection(set(range(3, self.tensor.shape[1]))))
            if self.attribute_dims is not None:
                attribute_dims = self.attribute_dims.copy()
                for key in self.attribute_dims.keys():
                    cur_attribute_dims = attribute_dims[key]
                    if isinstance(cur_attribute_dims, int):
                        cur_attribute_dims = [cur_attribute_dims]
                    intersect_attr = list(
                        set(cur_attribute_dims).intersection(set(keep_dims)))
                    if len(intersect_attr) == 1:
                        attribute_dims[key] = intersect_attr[0]
                    elif len(intersect_attr) > 1:
                        attribute_dims[key] = intersect_attr
                    else:
                        attribute_dims.pop(key)
            else:
                attribute_dims = None
        elif isinstance(item, (slice, np.ndarray, Tensor)):
            p = self.tensor[item]
            attribute_dims = self.attribute_dims
        else:
            raise NotImplementedError(f'Invalid slice {item}!')

        assert p.dim() == 2, \
            f'Indexing on Points with {item} failed to return a matrix!'
        return original_type(
            p, points_dim=p.shape[1], attribute_dims=attribute_dims)

    def __len__(self) -> int:
        """int: Number of points in the current object."""
        return self.tensor.shape[0]

    def __repr__(self) -> str:
        """str: Return a string that describes the object."""
        return self.__class__.__name__ + '(\n    ' + str(self.tensor) + ')'

    @classmethod
    def cat(cls, points_list: Sequence['BasePoints']) -> 'BasePoints':
        """Concatenate a list of Points into a single Points.

        Args:
            points_list (Sequence[:obj:`BasePoints`]): List of points.

        Returns:
            :obj:`BasePoints`: The concatenated points.
        """
        assert isinstance(points_list, (list, tuple))
        if len(points_list) == 0:
            return cls(torch.empty(0))
        assert all(isinstance(points, cls) for points in points_list)

        # use torch.cat (v.s. layers.cat)
        # so the returned points never share storage with input
        cat_points = cls(
            torch.cat([p.tensor for p in points_list], dim=0),
            points_dim=points_list[0].points_dim,
            attribute_dims=points_list[0].attribute_dims)
        return cat_points

    def numpy(self) -> np.ndarray:
        """Reload ``numpy`` from self.tensor."""
        return self.tensor.numpy()

    def to(self, device: Union[str, torch.device], *args,
           **kwargs) -> 'BasePoints':
        """Convert current points to a specific device.

        Args:
            device (str or :obj:`torch.device`): The name of the device.

        Returns:
            :obj:`BasePoints`: A new points object on the specific device.
        """
        original_type = type(self)
        return original_type(
            self.tensor.to(device, *args, **kwargs),
            points_dim=self.points_dim,
            attribute_dims=self.attribute_dims)

    def cpu(self) -> 'BasePoints':
        """Convert current points to cpu device.

        Returns:
            :obj:`BasePoints`: A new points object on the cpu device.
        """
        original_type = type(self)
        return original_type(
            self.tensor.cpu(),
            points_dim=self.points_dim,
            attribute_dims=self.attribute_dims)

    def cuda(self, *args, **kwargs) -> 'BasePoints':
        """Convert current points to cuda device.

        Returns:
            :obj:`BasePoints`: A new points object on the cuda device.
        """
        original_type = type(self)
        return original_type(
            self.tensor.cuda(*args, **kwargs),
            points_dim=self.points_dim,
            attribute_dims=self.attribute_dims)

    def clone(self) -> 'BasePoints':
        """Clone the points.

        Returns:
            :obj:`BasePoints`: Point object with the same properties as self.
        """
        original_type = type(self)
        return original_type(
            self.tensor.clone(),
            points_dim=self.points_dim,
            attribute_dims=self.attribute_dims)

    def detach(self) -> 'BasePoints':
        """Detach the points.

        Returns:
            :obj:`BasePoints`: Point object with the same properties as self.
        """
        original_type = type(self)
        return original_type(
            self.tensor.detach(),
            points_dim=self.points_dim,
            attribute_dims=self.attribute_dims)

    @property
    def device(self) -> torch.device:
        """torch.device: The device of the points are on."""
        return self.tensor.device

    def __iter__(self) -> Iterator[Tensor]:
        """Yield a point as a Tensor at a time.

        Returns:
            Iterator[Tensor]: A point of shape (points_dim, ).
        """
        yield from self.tensor

    def new_point(
            self, data: Union[Tensor, np.ndarray, Sequence[Sequence[float]]]
    ) -> 'BasePoints':
        """Create a new point object with data.

        The new point and its tensor has the similar properties as self and
        self.tensor, respectively.

        Args:
            data (Tensor or np.ndarray or Sequence[Sequence[float]]): Data to
                be copied.

        Returns:
            :obj:`BasePoints`: A new point object with ``data``, the object's
            other properties are similar to ``self``.
        """
        new_tensor = self.tensor.new_tensor(data) \
            if not isinstance(data, Tensor) else data.to(self.device)
        original_type = type(self)
        return original_type(
            new_tensor,
            points_dim=self.points_dim,
            attribute_dims=self.attribute_dims)


# ------------------------------------- BaseInstance3DBoxes -------------------------------
class BaseInstance3DBoxes:
    """Base class for 3D Boxes.

    Note:
        The box is bottom centered, i.e. the relative position of origin in the
        box is (0.5, 0.5, 0).

    Args:
        tensor (Tensor or np.ndarray or Sequence[Sequence[float]]): The boxes
            data with shape (N, box_dim).
        box_dim (int): Number of the dimension of a box. Each row is
            (x, y, z, x_size, y_size, z_size, yaw). Defaults to 7.
        with_yaw (bool): Whether the box is with yaw rotation. If False, the
            value of yaw will be set to 0 as minmax boxes. Defaults to True.
        origin (Tuple[float]): Relative position of the box origin.
            Defaults to (0.5, 0.5, 0). This will guide the box be converted to
            (0.5, 0.5, 0) mode.

    Attributes:
        tensor (Tensor): Float matrix with shape (N, box_dim).
        box_dim (int): Integer indicating the dimension of a box. Each row is
            (x, y, z, x_size, y_size, z_size, yaw, ...).
        with_yaw (bool): If True, the value of yaw will be set to 0 as minmax
            boxes.
    """

    YAW_AXIS: int = 0

    def __init__(
            self,
            tensor: Union[Tensor, np.ndarray, Sequence[Sequence[float]]],
            box_dim: int = 7,
            with_yaw: bool = True,
            origin: Tuple[float, float, float] = (0.5, 0.5, 0)
    ) -> None:
        if isinstance(tensor, Tensor):
            device = tensor.device
        else:
            device = torch.device('cpu')
        tensor = torch.as_tensor(tensor, dtype=torch.float32, device=device)
        if tensor.numel() == 0:
            # Use reshape, so we don't end up creating a new tensor that does
            # not depend on the inputs (and consequently confuses jit)
            tensor = tensor.reshape((-1, box_dim))
        assert tensor.dim() == 2 and tensor.size(-1) == box_dim, \
            ('The box dimension must be 2 and the length of the last '
             f'dimension must be {box_dim}, but got boxes with shape '
             f'{tensor.shape}.')

        if tensor.shape[-1] == 6:
            # If the dimension of boxes is 6, we expand box_dim by padding 0 as
            # a fake yaw and set with_yaw to False
            assert box_dim == 6
            fake_rot = tensor.new_zeros(tensor.shape[0], 1)
            tensor = torch.cat((tensor, fake_rot), dim=-1)
            self.box_dim = box_dim + 1
            self.with_yaw = False
        else:
            self.box_dim = box_dim
            self.with_yaw = with_yaw
        self.tensor = tensor.clone()

        if origin != (0.5, 0.5, 0):
            dst = self.tensor.new_tensor((0.5, 0.5, 0))
            src = self.tensor.new_tensor(origin)
            self.tensor[:, :3] += self.tensor[:, 3:6] * (dst - src)

    @property
    def shape(self) -> torch.Size:
        """torch.Size: Shape of boxes."""
        return self.tensor.shape

    @property
    def volume(self) -> Tensor:
        """Tensor: A vector with volume of each box in shape (N, )."""
        return self.tensor[:, 3] * self.tensor[:, 4] * self.tensor[:, 5]

    @property
    def dims(self) -> Tensor:
        """Tensor: Size dimensions of each box in shape (N, 3)."""
        return self.tensor[:, 3:6]

    @property
    def yaw(self) -> Tensor:
        """Tensor: A vector with yaw of each box in shape (N, )."""
        return self.tensor[:, 6]

    @property
    def height(self) -> Tensor:
        """Tensor: A vector with height of each box in shape (N, )."""
        return self.tensor[:, 5]

    @property
    def top_height(self) -> Tensor:
        """Tensor: A vector with top height of each box in shape (N, )."""
        return self.bottom_height + self.height

    @property
    def bottom_height(self) -> Tensor:
        """Tensor: A vector with bottom height of each box in shape (N, )."""
        return self.tensor[:, 2]

    @property
    def center(self) -> Tensor:
        """Calculate the center of all the boxes.

        Note:
            In MMDetection3D's convention, the bottom center is usually taken
            as the default center.

            The relative position of the centers in different kinds of boxes
            are different, e.g., the relative center of a boxes is
            (0.5, 1.0, 0.5) in camera and (0.5, 0.5, 0) in lidar. It is
            recommended to use ``bottom_center`` or ``gravity_center`` for
            clearer usage.

        Returns:
            Tensor: A tensor with center of each box in shape (N, 3).
        """
        return self.bottom_center

    @property
    def bottom_center(self) -> Tensor:
        """Tensor: A tensor with center of each box in shape (N, 3)."""
        return self.tensor[:, :3]

    @property
    def gravity_center(self) -> Tensor:
        """Tensor: A tensor with center of each box in shape (N, 3)."""
        bottom_center = self.bottom_center
        gravity_center = torch.zeros_like(bottom_center)
        gravity_center[:, :2] = bottom_center[:, :2]
        gravity_center[:, 2] = bottom_center[:, 2] + self.tensor[:, 5] * 0.5
        return gravity_center

    @property
    def corners(self) -> Tensor:
        """Tensor: A tensor with 8 corners of each box in shape (N, 8, 3)."""
        pass

    @property
    def bev(self) -> Tensor:
        """Tensor: 2D BEV box of each box with rotation in XYWHR format, in
        shape (N, 5)."""
        return self.tensor[:, [0, 1, 3, 4, 6]]

    @property
    def nearest_bev(self) -> Tensor:
        """Tensor: A tensor of 2D BEV box of each box without rotation."""
        # Obtain BEV boxes with rotation in XYWHR format
        bev_rotated_boxes = self.bev
        # convert the rotation to a valid range
        rotations = bev_rotated_boxes[:, -1]
        normed_rotations = torch.abs(limit_period(rotations, 0.5, np.pi))

        # find the center of boxes
        conditions = (normed_rotations > np.pi / 4)[..., None]
        bboxes_xywh = torch.where(conditions, bev_rotated_boxes[:,
                                              [0, 1, 3, 2]],
                                  bev_rotated_boxes[:, :4])

        centers = bboxes_xywh[:, :2]
        dims = bboxes_xywh[:, 2:]
        bev_boxes = torch.cat([centers - dims / 2, centers + dims / 2], dim=-1)
        return bev_boxes

    def in_range_bev(
            self, box_range: Union[Tensor, np.ndarray,
            Sequence[float]]) -> Tensor:
        """Check whether the boxes are in the given range.

        Args:
            box_range (Tensor or np.ndarray or Sequence[float]): The range of
                box in order of (x_min, y_min, x_max, y_max).

        Note:
            The original implementation of SECOND checks whether boxes in a
            range by checking whether the points are in a convex polygon, we
            reduce the burden for simpler cases.

        Returns:
            Tensor: A binary vector indicating whether each box is inside the
            reference range.
        """
        in_range_flags = ((self.bev[:, 0] > box_range[0])
                          & (self.bev[:, 1] > box_range[1])
                          & (self.bev[:, 0] < box_range[2])
                          & (self.bev[:, 1] < box_range[3]))
        return in_range_flags

    @abstractmethod
    def rotate(
            self,
            angle: Union[Tensor, np.ndarray, float],
            points: Optional[Union[Tensor, np.ndarray, BasePoints]] = None
    ) -> Union[Tuple[Tensor, Tensor], Tuple[np.ndarray, np.ndarray], Tuple[
        BasePoints, Tensor], None]:
        """Rotate boxes with points (optional) with the given angle or rotation
        matrix.

        Args:
            angle (Tensor or np.ndarray or float): Rotation angle or rotation
                matrix.
            points (Tensor or np.ndarray or :obj:`BasePoints`, optional):
                Points to rotate. Defaults to None.

        Returns:
            tuple or None: When ``points`` is None, the function returns None,
            otherwise it returns the rotated points and the rotation matrix
            ``rot_mat_T``.
        """
        pass

    @abstractmethod
    def flip(
            self,
            bev_direction: str = 'horizontal',
            points: Optional[Union[Tensor, np.ndarray, BasePoints]] = None
    ) -> Union[Tensor, np.ndarray, BasePoints, None]:
        """Flip the boxes in BEV along given BEV direction.

        Args:
            bev_direction (str): Direction by which to flip. Can be chosen from
                'horizontal' and 'vertical'. Defaults to 'horizontal'.
            points (Tensor or np.ndarray or :obj:`BasePoints`, optional):
                Points to flip. Defaults to None.

        Returns:
            Tensor or np.ndarray or :obj:`BasePoints` or None: When ``points``
            is None, the function returns None, otherwise it returns the
            flipped points.
        """
        pass

    def translate(self, trans_vector: Union[Tensor, np.ndarray]) -> None:
        """Translate boxes with the given translation vector.

        Args:
            trans_vector (Tensor or np.ndarray): Translation vector of size
                1x3.
        """
        if not isinstance(trans_vector, Tensor):
            trans_vector = self.tensor.new_tensor(trans_vector)
        self.tensor[:, :3] += trans_vector

    def in_range_3d(
            self, box_range: Union[Tensor, np.ndarray,
            Sequence[float]]) -> Tensor:
        """Check whether the boxes are in the given range.

        Args:
            box_range (Tensor or np.ndarray or Sequence[float]): The range of
                box (x_min, y_min, z_min, x_max, y_max, z_max).

        Note:
            In the original implementation of SECOND, checking whether a box in
            the range checks whether the points are in a convex polygon, we try
            to reduce the burden for simpler cases.

        Returns:
            Tensor: A binary vector indicating whether each point is inside the
            reference range.
        """
        gravity_center = self.gravity_center
        in_range_flags = ((gravity_center[:, 0] > box_range[0])
                          & (gravity_center[:, 1] > box_range[1])
                          & (gravity_center[:, 2] > box_range[2])
                          & (gravity_center[:, 0] < box_range[3])
                          & (gravity_center[:, 1] < box_range[4])
                          & (gravity_center[:, 2] < box_range[5]))
        return in_range_flags

    @abstractmethod
    def convert_to(self,
                   dst: int,
                   rt_mat: Optional[Union[Tensor, np.ndarray]] = None,
                   correct_yaw: bool = False) -> 'BaseInstance3DBoxes':
        """Convert self to ``dst`` mode.

        Args:
            dst (int): The target Box mode.
            rt_mat (Tensor or np.ndarray, optional): The rotation and
                translation matrix between different coordinates.
                Defaults to None. The conversion from ``src`` coordinates to
                ``dst`` coordinates usually comes along the change of sensors,
                e.g., from camera to LiDAR. This requires a transformation
                matrix.
            correct_yaw (bool): Whether to convert the yaw angle to the target
                coordinate. Defaults to False.

        Returns:
            :obj:`BaseInstance3DBoxes`: The converted box of the same type in
            the ``dst`` mode.
        """
        pass

    def scale(self, scale_factor: float) -> None:
        """Scale the box with horizontal and vertical scaling factors.

        Args:
            scale_factors (float): Scale factors to scale the boxes.
        """
        self.tensor[:, :6] *= scale_factor
        self.tensor[:, 7:] *= scale_factor  # velocity

    def limit_yaw(self, offset: float = 0.5, period: float = np.pi) -> None:
        """Limit the yaw to a given period and offset.

        Args:
            offset (float): The offset of the yaw. Defaults to 0.5.
            period (float): The expected period. Defaults to np.pi.
        """
        self.tensor[:, 6] = limit_period(self.tensor[:, 6], offset, period)

    def nonempty(self, threshold: float = 0.0) -> Tensor:
        """Find boxes that are non-empty.

        A box is considered empty if either of its side is no larger than
        threshold.

        Args:
            threshold (float): The threshold of minimal sizes. Defaults to 0.0.

        Returns:
            Tensor: A binary vector which represents whether each box is empty
            (False) or non-empty (True).
        """
        box = self.tensor
        size_x = box[..., 3]
        size_y = box[..., 4]
        size_z = box[..., 5]
        keep = ((size_x > threshold)
                & (size_y > threshold) & (size_z > threshold))
        return keep

    def __getitem__(
            self, item: Union[int, slice, np.ndarray,
            Tensor]) -> 'BaseInstance3DBoxes':
        """
        Args:
            item (int or slice or np.ndarray or Tensor): Index of boxes.

        Note:
            The following usage are allowed:

            1. `new_boxes = boxes[3]`: Return a `Boxes` that contains only one
               box.
            2. `new_boxes = boxes[2:10]`: Return a slice of boxes.
            3. `new_boxes = boxes[vector]`: Where vector is a
               torch.BoolTensor with `length = len(boxes)`. Nonzero elements in
               the vector will be selected.

            Note that the returned Boxes might share storage with this Boxes,
            subject to PyTorch's indexing semantics.

        Returns:
            :obj:`BaseInstance3DBoxes`: A new object of
            :class:`BaseInstance3DBoxes` after indexing.
        """
        original_type = type(self)
        if isinstance(item, int):
            return original_type(
                self.tensor[item].view(1, -1),
                box_dim=self.box_dim,
                with_yaw=self.with_yaw)
        b = self.tensor[item]
        assert b.dim() == 2, \
            f'Indexing on Boxes with {item} failed to return a matrix!'
        return original_type(b, box_dim=self.box_dim, with_yaw=self.with_yaw)

    def __len__(self) -> int:
        """int: Number of boxes in the current object."""
        return self.tensor.shape[0]

    def __repr__(self) -> str:
        """str: Return a string that describes the object."""
        return self.__class__.__name__ + '(\n    ' + str(self.tensor) + ')'

    @classmethod
    def cat(cls, boxes_list: Sequence['BaseInstance3DBoxes']
            ) -> 'BaseInstance3DBoxes':
        """Concatenate a list of Boxes into a single Boxes.

        Args:
            boxes_list (Sequence[:obj:`BaseInstance3DBoxes`]): List of boxes.

        Returns:
            :obj:`BaseInstance3DBoxes`: The concatenated boxes.
        """
        assert isinstance(boxes_list, (list, tuple))
        if len(boxes_list) == 0:
            return cls(torch.empty(0))
        assert all(isinstance(box, cls) for box in boxes_list)

        # use torch.cat (v.s. layers.cat)
        # so the returned boxes never share storage with input
        cat_boxes = cls(
            torch.cat([b.tensor for b in boxes_list], dim=0),
            box_dim=boxes_list[0].box_dim,
            with_yaw=boxes_list[0].with_yaw)
        return cat_boxes

    def numpy(self) -> np.ndarray:
        """Reload ``numpy`` from self.tensor."""
        return self.tensor.numpy()

    def to(self, device: Union[str, torch.device], *args,
           **kwargs) -> 'BaseInstance3DBoxes':
        """Convert current boxes to a specific device.

        Args:
            device (str or :obj:`torch.device`): The name of the device.

        Returns:
            :obj:`BaseInstance3DBoxes`: A new boxes object on the specific
            device.
        """
        original_type = type(self)
        return original_type(
            self.tensor.to(device, *args, **kwargs),
            box_dim=self.box_dim,
            with_yaw=self.with_yaw)

    def cpu(self) -> 'BaseInstance3DBoxes':
        """Convert current boxes to cpu device.

        Returns:
            :obj:`BaseInstance3DBoxes`: A new boxes object on the cpu device.
        """
        original_type = type(self)
        return original_type(
            self.tensor.cpu(), box_dim=self.box_dim, with_yaw=self.with_yaw)

    def cuda(self, *args, **kwargs) -> 'BaseInstance3DBoxes':
        """Convert current boxes to cuda device.

        Returns:
            :obj:`BaseInstance3DBoxes`: A new boxes object on the cuda device.
        """
        original_type = type(self)
        return original_type(
            self.tensor.cuda(*args, **kwargs),
            box_dim=self.box_dim,
            with_yaw=self.with_yaw)

    def clone(self) -> 'BaseInstance3DBoxes':
        """Clone the boxes.

        Returns:
            :obj:`BaseInstance3DBoxes`: Box object with the same properties as
            self.
        """
        original_type = type(self)
        return original_type(
            self.tensor.clone(), box_dim=self.box_dim, with_yaw=self.with_yaw)

    def detach(self) -> 'BaseInstance3DBoxes':
        """Detach the boxes.

        Returns:
            :obj:`BaseInstance3DBoxes`: Box object with the same properties as
            self.
        """
        original_type = type(self)
        return original_type(
            self.tensor.detach(), box_dim=self.box_dim, with_yaw=self.with_yaw)

    @property
    def device(self) -> torch.device:
        """torch.device: The device of the boxes are on."""
        return self.tensor.device

    def __iter__(self) -> Iterator[Tensor]:
        """Yield a box as a Tensor at a time.

        Returns:
            Iterator[Tensor]: A box of shape (box_dim, ).
        """
        yield from self.tensor

    @classmethod
    def height_overlaps(cls, boxes1: 'BaseInstance3DBoxes',
                        boxes2: 'BaseInstance3DBoxes') -> Tensor:
        """Calculate height overlaps of two boxes.

        Note:
            This function calculates the height overlaps between ``boxes1`` and
            ``boxes2``, ``boxes1`` and ``boxes2`` should be in the same type.

        Args:
            boxes1 (:obj:`BaseInstance3DBoxes`): Boxes 1 contain N boxes.
            boxes2 (:obj:`BaseInstance3DBoxes`): Boxes 2 contain M boxes.

        Returns:
            Tensor: Calculated height overlap of the boxes.
        """
        assert isinstance(boxes1, BaseInstance3DBoxes)
        assert isinstance(boxes2, BaseInstance3DBoxes)
        assert type(boxes1) == type(boxes2), \
            '"boxes1" and "boxes2" should be in the same type, ' \
            f'but got {type(boxes1)} and {type(boxes2)}.'

        boxes1_top_height = boxes1.top_height.view(-1, 1)
        boxes1_bottom_height = boxes1.bottom_height.view(-1, 1)
        boxes2_top_height = boxes2.top_height.view(1, -1)
        boxes2_bottom_height = boxes2.bottom_height.view(1, -1)

        heighest_of_bottom = torch.max(boxes1_bottom_height,
                                       boxes2_bottom_height)
        lowest_of_top = torch.min(boxes1_top_height, boxes2_top_height)
        overlaps_h = torch.clamp(lowest_of_top - heighest_of_bottom, min=0)
        return overlaps_h

    @classmethod
    def overlaps(cls,
                 boxes1: 'BaseInstance3DBoxes',
                 boxes2: 'BaseInstance3DBoxes',
                 mode: str = 'iou') -> Tensor:
        """Calculate 3D overlaps of two boxes.

        Note:
            This function calculates the overlaps between ``boxes1`` and
            ``boxes2``, ``boxes1`` and ``boxes2`` should be in the same type.

        Args:
            boxes1 (:obj:`BaseInstance3DBoxes`): Boxes 1 contain N boxes.
            boxes2 (:obj:`BaseInstance3DBoxes`): Boxes 2 contain M boxes.
            mode (str): Mode of iou calculation. Defaults to 'iou'.

        Returns:
            Tensor: Calculated 3D overlap of the boxes.
        """
        assert isinstance(boxes1, BaseInstance3DBoxes)
        assert isinstance(boxes2, BaseInstance3DBoxes)
        assert type(boxes1) == type(boxes2), \
            '"boxes1" and "boxes2" should be in the same type, ' \
            f'but got {type(boxes1)} and {type(boxes2)}.'

        assert mode in ['iou', 'iof']

        rows = len(boxes1)
        cols = len(boxes2)
        if rows * cols == 0:
            return boxes1.tensor.new(rows, cols)

        # height overlap
        overlaps_h = cls.height_overlaps(boxes1, boxes2)

        # Restrict the min values of W and H to avoid memory overflow in
        # ``box_iou_rotated``.
        boxes1_bev, boxes2_bev = boxes1.bev, boxes2.bev
        boxes1_bev[:, 2:4] = boxes1_bev[:, 2:4].clamp(min=1e-4)
        boxes2_bev[:, 2:4] = boxes2_bev[:, 2:4].clamp(min=1e-4)

        # bev overlap
        iou2d = box_iou_rotated(boxes1_bev, boxes2_bev)
        areas1 = (boxes1_bev[:, 2] * boxes1_bev[:, 3]).unsqueeze(1).expand(
            rows, cols)
        areas2 = (boxes2_bev[:, 2] * boxes2_bev[:, 3]).unsqueeze(0).expand(
            rows, cols)
        overlaps_bev = iou2d * (areas1 + areas2) / (1 + iou2d)

        # 3d overlaps
        overlaps_3d = overlaps_bev.to(boxes1.device) * overlaps_h

        volume1 = boxes1.volume.view(-1, 1)
        volume2 = boxes2.volume.view(1, -1)

        if mode == 'iou':
            # the clamp func is used to avoid division of 0
            iou3d = overlaps_3d / torch.clamp(
                volume1 + volume2 - overlaps_3d, min=1e-8)
        else:
            iou3d = overlaps_3d / torch.clamp(volume1, min=1e-8)

        return iou3d

    def new_box(
            self, data: Union[Tensor, np.ndarray, Sequence[Sequence[float]]]
    ) -> 'BaseInstance3DBoxes':
        """Create a new box object with data.

        The new box and its tensor has the similar properties as self and
        self.tensor, respectively.

        Args:
            data (Tensor or np.ndarray or Sequence[Sequence[float]]): Data to
                be copied.

        Returns:
            :obj:`BaseInstance3DBoxes`: A new bbox object with ``data``, the
            object's other properties are similar to ``self``.
        """
        new_tensor = self.tensor.new_tensor(data) \
            if not isinstance(data, Tensor) else data.to(self.device)
        original_type = type(self)
        return original_type(
            new_tensor, box_dim=self.box_dim, with_yaw=self.with_yaw)

    def points_in_boxes_part(
            self,
            points: Tensor,
            boxes_override: Optional[Tensor] = None) -> Tensor:
        """Find the box in which each point is.

        Args:
            points (Tensor): Points in shape (1, M, 3) or (M, 3), 3 dimensions
                are (x, y, z) in LiDAR or depth coordinate.
            boxes_override (Tensor, optional): Boxes to override `self.tensor`.
                Defaults to None.

        Note:
            If a point is enclosed by multiple boxes, the index of the first
            box will be returned.

        Returns:
            Tensor: The index of the first box that each point is in with shape
            (M, ). Default value is -1 (if the point is not enclosed by any
            box).
        """
        if boxes_override is not None:
            boxes = boxes_override
        else:
            boxes = self.tensor

        points_clone = points.clone()[..., :3]
        if points_clone.dim() == 2:
            points_clone = points_clone.unsqueeze(0)
        else:
            assert points_clone.dim() == 3 and points_clone.shape[0] == 1

        boxes = boxes.to(points_clone.device).unsqueeze(0)
        box_idx = points_in_boxes_part(points_clone, boxes)

        return box_idx.squeeze(0)

    def points_in_boxes_all(self,
                            points: Tensor,
                            boxes_override: Optional[Tensor] = None) -> Tensor:
        """Find all boxes in which each point is.

        Args:
            points (Tensor): Points in shape (1, M, 3) or (M, 3), 3 dimensions
                are (x, y, z) in LiDAR or depth coordinate.
            boxes_override (Tensor, optional): Boxes to override `self.tensor`.
                Defaults to None.

        Returns:
            Tensor: A tensor indicating whether a point is in a box with shape
            (M, T). T is the number of boxes. Denote this tensor as A, it the
            m^th point is in the t^th box, then `A[m, t] == 1`, otherwise
            `A[m, t] == 0`.
        """
        if boxes_override is not None:
            boxes = boxes_override
        else:
            boxes = self.tensor

        points_clone = points.clone()[..., :3]
        if points_clone.dim() == 2:
            points_clone = points_clone.unsqueeze(0)
        else:
            assert points_clone.dim() == 3 and points_clone.shape[0] == 1

        boxes = boxes.to(points_clone.device).unsqueeze(0)
        box_idxs_of_pts = points_in_boxes_all(points_clone, boxes)

        return box_idxs_of_pts.squeeze(0)

    def points_in_boxes(self,
                        points: Tensor,
                        boxes_override: Optional[Tensor] = None) -> Tensor:
        warnings.warn('DeprecationWarning: points_in_boxes is a deprecated '
                      'method, please consider using points_in_boxes_part.')
        return self.points_in_boxes_part(points, boxes_override)

    def points_in_boxes_batch(
            self,
            points: Tensor,
            boxes_override: Optional[Tensor] = None) -> Tensor:
        warnings.warn('DeprecationWarning: points_in_boxes_batch is a '
                      'deprecated method, please consider using '
                      'points_in_boxes_all.')
        return self.points_in_boxes_all(points, boxes_override)


# ------------------------------------- CameraInstance3D -------------------------------
@array_converter(apply_to=('points', 'angles'))
def rotation_3d_in_axis(
        points: Union[np.ndarray, Tensor],
        angles: Union[np.ndarray, Tensor, float],
        axis: int = 0,
        return_mat: bool = False,
        clockwise: bool = False
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[Tensor, Tensor], np.ndarray,
Tensor]:
    """Rotate points by angles according to axis.

    Args:
        points (np.ndarray or Tensor): Points with shape (N, M, 3).
        angles (np.ndarray or Tensor or float): Vector of angles with shape
            (N, ).
        axis (int): The axis to be rotated. Defaults to 0.
        return_mat (bool): Whether or not to return the rotation matrix
            (transposed). Defaults to False.
        clockwise (bool): Whether the rotation is clockwise. Defaults to False.

    Raises:
        ValueError: When the axis is not in range [-3, -2, -1, 0, 1, 2], it
            will raise ValueError.

    Returns:
        Tuple[np.ndarray, np.ndarray] or Tuple[Tensor, Tensor] or np.ndarray or
        Tensor: Rotated points with shape (N, M, 3) and rotation matrix with
        shape (N, 3, 3).
    """
    batch_free = len(points.shape) == 2
    if batch_free:
        points = points[None]

    if isinstance(angles, float) or len(angles.shape) == 0:
        angles = torch.full(points.shape[:1], angles)

    assert len(points.shape) == 3 and len(angles.shape) == 1 and \
           points.shape[0] == angles.shape[0], 'Incorrect shape of points ' \
                                               f'angles: {points.shape}, {angles.shape}'

    assert points.shape[-1] in [2, 3], \
        f'Points size should be 2 or 3 instead of {points.shape[-1]}'

    rot_sin = torch.sin(angles)
    rot_cos = torch.cos(angles)
    ones = torch.ones_like(rot_cos)
    zeros = torch.zeros_like(rot_cos)

    if points.shape[-1] == 3:
        if axis == 1 or axis == -2:
            rot_mat_T = torch.stack([
                torch.stack([rot_cos, zeros, -rot_sin]),
                torch.stack([zeros, ones, zeros]),
                torch.stack([rot_sin, zeros, rot_cos])
            ])
        elif axis == 2 or axis == -1:
            rot_mat_T = torch.stack([
                torch.stack([rot_cos, rot_sin, zeros]),
                torch.stack([-rot_sin, rot_cos, zeros]),
                torch.stack([zeros, zeros, ones])
            ])
        elif axis == 0 or axis == -3:
            rot_mat_T = torch.stack([
                torch.stack([ones, zeros, zeros]),
                torch.stack([zeros, rot_cos, rot_sin]),
                torch.stack([zeros, -rot_sin, rot_cos])
            ])
        else:
            raise ValueError(
                f'axis should in range [-3, -2, -1, 0, 1, 2], got {axis}')
    else:
        rot_mat_T = torch.stack([
            torch.stack([rot_cos, rot_sin]),
            torch.stack([-rot_sin, rot_cos])
        ])

    if clockwise:
        rot_mat_T = rot_mat_T.transpose(0, 1)

    if points.shape[0] == 0:
        points_new = points
    else:
        points_new = torch.einsum('aij,jka->aik', points, rot_mat_T)

    if batch_free:
        points_new = points_new.squeeze(0)

    if return_mat:
        rot_mat_T = torch.einsum('jka->ajk', rot_mat_T)
        if batch_free:
            rot_mat_T = rot_mat_T.squeeze(0)
        return points_new, rot_mat_T
    else:
        return points_new


class CameraInstance3DBoxes(BaseInstance3DBoxes):
    """3D boxes of instances in CAM coordinates.

    Coordinates in Camera:

    .. code-block:: none

                z front (yaw=-0.5*pi)
               /
              /
             0 ------> x right (yaw=0)
             |
             |
             v
        down y

    The relative coordinate of bottom center in a CAM box is (0.5, 1.0, 0.5),
    and the yaw is around the y axis, thus the rotation axis=1. The yaw is 0 at
    the positive direction of x axis, and decreases from the positive direction
    of x to the positive direction of z.

    Args:
        tensor (Tensor or np.ndarray or Sequence[Sequence[float]]): The boxes
            data with shape (N, box_dim).
        box_dim (int): Number of the dimension of a box. Each row is
            (x, y, z, x_size, y_size, z_size, yaw). Defaults to 7.
        with_yaw (bool): Whether the box is with yaw rotation. If False, the
            value of yaw will be set to 0 as minmax boxes. Defaults to True.
        origin (Tuple[float]): Relative position of the box origin.
            Defaults to (0.5, 1.0, 0.5). This will guide the box be converted
            to (0.5, 1.0, 0.5) mode.

    Attributes:
        tensor (Tensor): Float matrix with shape (N, box_dim).
        box_dim (int): Integer indicating the dimension of a box. Each row is
            (x, y, z, x_size, y_size, z_size, yaw, ...).
        with_yaw (bool): If True, the value of yaw will be set to 0 as minmax
            boxes.
    """
    YAW_AXIS = 1

    def __init__(
            self,
            tensor: Union[Tensor, np.ndarray, Sequence[Sequence[float]]],
            box_dim: int = 7,
            with_yaw: bool = True,
            origin: Tuple[float, float, float] = (0.5, 1.0, 0.5)
    ) -> None:
        if isinstance(tensor, Tensor):
            device = tensor.device
        else:
            device = torch.device('cpu')
        tensor = torch.as_tensor(tensor, dtype=torch.float32, device=device)
        if tensor.numel() == 0:
            # Use reshape, so we don't end up creating a new tensor that does
            # not depend on the inputs (and consequently confuses jit)
            tensor = tensor.reshape((-1, box_dim))
        assert tensor.dim() == 2 and tensor.size(-1) == box_dim, \
            ('The box dimension must be 2 and the length of the last '
             f'dimension must be {box_dim}, but got boxes with shape '
             f'{tensor.shape}.')

        if tensor.shape[-1] == 6:
            # If the dimension of boxes is 6, we expand box_dim by padding 0 as
            # a fake yaw and set with_yaw to False
            assert box_dim == 6
            fake_rot = tensor.new_zeros(tensor.shape[0], 1)
            tensor = torch.cat((tensor, fake_rot), dim=-1)
            self.box_dim = box_dim + 1
            self.with_yaw = False
        else:
            self.box_dim = box_dim
            self.with_yaw = with_yaw
        self.tensor = tensor.clone()

        if origin != (0.5, 1.0, 0.5):
            dst = self.tensor.new_tensor((0.5, 1.0, 0.5))
            src = self.tensor.new_tensor(origin)
            self.tensor[:, :3] += self.tensor[:, 3:6] * (dst - src)

    @property
    def height(self) -> Tensor:
        """Tensor: A vector with height of each box in shape (N, )."""
        return self.tensor[:, 4]

    @property
    def top_height(self) -> Tensor:
        """Tensor: A vector with top height of each box in shape (N, )."""
        # the positive direction is down rather than up
        return self.bottom_height - self.height

    @property
    def bottom_height(self) -> Tensor:
        """Tensor: A vector with bottom height of each box in shape (N, )."""
        return self.tensor[:, 1]

    @property
    def local_yaw(self) -> Tensor:
        """Tensor: A vector with local yaw of each box in shape (N, ).
        local_yaw equals to alpha in kitti, which is commonly used in monocular
        3D object detection task, so only :obj:`CameraInstance3DBoxes` has the
        property."""
        yaw = self.yaw
        loc = self.gravity_center
        local_yaw = yaw2local(yaw, loc)

        return local_yaw

    @property
    def gravity_center(self) -> Tensor:
        """Tensor: A tensor with center of each box in shape (N, 3)."""
        bottom_center = self.bottom_center
        gravity_center = torch.zeros_like(bottom_center)
        gravity_center[:, [0, 2]] = bottom_center[:, [0, 2]]
        gravity_center[:, 1] = bottom_center[:, 1] - self.tensor[:, 4] * 0.5
        return gravity_center

    @property
    def corners(self) -> Tensor:
        """Convert boxes to corners in clockwise order, in the form of (x0y0z0,
        x0y0z1, x0y1z1, x0y1z0, x1y0z0, x1y0z1, x1y1z1, x1y1z0).

        .. code-block:: none

                         front z
                              /
                             /
               (x0, y0, z1) + -----------  + (x1, y0, z1)
                           /|            / |
                          / |           /  |
            (x0, y0, z0) + ----------- +   + (x1, y1, z1)
                         |  /      .   |  /
                         | / origin    | /
            (x0, y1, z0) + ----------- + -------> right x
                         |             (x1, y1, z0)
                         |
                         v
                    down y

        Returns:
            Tensor: A tensor with 8 corners of each box in shape (N, 8, 3).
        """
        if self.tensor.numel() == 0:
            return torch.empty([0, 8, 3], device=self.tensor.device)

        dims = self.dims
        corners_norm = torch.from_numpy(
            np.stack(np.unravel_index(np.arange(8), [2] * 3), axis=1)).to(
            device=dims.device, dtype=dims.dtype)

        corners_norm = corners_norm[[0, 1, 3, 2, 4, 5, 7, 6]]
        # use relative origin (0.5, 1, 0.5)
        corners_norm = corners_norm - dims.new_tensor([0.5, 1, 0.5])
        corners = dims.view([-1, 1, 3]) * corners_norm.reshape([1, 8, 3])

        corners = rotation_3d_in_axis(
            corners, self.tensor[:, 6], axis=self.YAW_AXIS)
        corners += self.tensor[:, :3].view(-1, 1, 3)
        return corners

    @property
    def bev(self) -> Tensor:
        """Tensor: 2D BEV box of each box with rotation in XYWHR format, in
        shape (N, 5)."""
        bev = self.tensor[:, [0, 2, 3, 5, 6]].clone()
        # positive direction of the gravity axis
        # in cam coord system points to the earth
        # so the bev yaw angle needs to be reversed
        bev[:, -1] = -bev[:, -1]
        return bev

    def rotate(
            self,
            angle: Union[Tensor, np.ndarray, float],
            points: Optional[Union[Tensor, np.ndarray, BasePoints]] = None
    ) -> Union[Tuple[Tensor, Tensor], Tuple[np.ndarray, np.ndarray], Tuple[
        BasePoints, Tensor], None]:
        """Rotate boxes with points (optional) with the given angle or rotation
        matrix.

        Args:
            angle (Tensor or np.ndarray or float): Rotation angle or rotation
                matrix.
            points (Tensor or np.ndarray or :obj:`BasePoints`, optional):
                Points to rotate. Defaults to None.

        Returns:
            tuple or None: When ``points`` is None, the function returns None,
            otherwise it returns the rotated points and the rotation matrix
            ``rot_mat_T``.
        """
        if not isinstance(angle, Tensor):
            angle = self.tensor.new_tensor(angle)

        assert angle.shape == torch.Size([3, 3]) or angle.numel() == 1, \
            f'invalid rotation angle shape {angle.shape}'

        if angle.numel() == 1:
            self.tensor[:, 0:3], rot_mat_T = rotation_3d_in_axis(
                self.tensor[:, 0:3],
                angle,
                axis=self.YAW_AXIS,
                return_mat=True)
        else:
            rot_mat_T = angle
            rot_sin = rot_mat_T[2, 0]
            rot_cos = rot_mat_T[0, 0]
            angle = np.arctan2(rot_sin, rot_cos)
            self.tensor[:, 0:3] = self.tensor[:, 0:3] @ rot_mat_T

        self.tensor[:, 6] += angle

        if points is not None:
            if isinstance(points, Tensor):
                points[:, :3] = points[:, :3] @ rot_mat_T
            elif isinstance(points, np.ndarray):
                rot_mat_T = rot_mat_T.cpu().numpy()
                points[:, :3] = np.dot(points[:, :3], rot_mat_T)
            elif isinstance(points, BasePoints):
                points.rotate(rot_mat_T)
            else:
                raise ValueError
            return points, rot_mat_T

    def flip(
            self,
            bev_direction: str = 'horizontal',
            points: Optional[Union[Tensor, np.ndarray, BasePoints]] = None
    ) -> Union[Tensor, np.ndarray, BasePoints, None]:
        """Flip the boxes in BEV along given BEV direction.

        In CAM coordinates, it flips the x (horizontal) or z (vertical) axis.

        Args:
            bev_direction (str): Direction by which to flip. Can be chosen from
                'horizontal' and 'vertical'. Defaults to 'horizontal'.
            points (Tensor or np.ndarray or :obj:`BasePoints`, optional):
                Points to flip. Defaults to None.

        Returns:
            Tensor or np.ndarray or :obj:`BasePoints` or None: When ``points``
            is None, the function returns None, otherwise it returns the
            flipped points.
        """
        assert bev_direction in ('horizontal', 'vertical')
        if bev_direction == 'horizontal':
            self.tensor[:, 0::7] = -self.tensor[:, 0::7]
            if self.with_yaw:
                self.tensor[:, 6] = -self.tensor[:, 6] + np.pi
        elif bev_direction == 'vertical':
            self.tensor[:, 2::7] = -self.tensor[:, 2::7]
            if self.with_yaw:
                self.tensor[:, 6] = -self.tensor[:, 6]

        if points is not None:
            assert isinstance(points, (Tensor, np.ndarray, BasePoints))
            if isinstance(points, (Tensor, np.ndarray)):
                if bev_direction == 'horizontal':
                    points[:, 0] = -points[:, 0]
                elif bev_direction == 'vertical':
                    points[:, 2] = -points[:, 2]
            elif isinstance(points, BasePoints):
                points.flip(bev_direction)
            return points

    @classmethod
    def height_overlaps(cls, boxes1: 'CameraInstance3DBoxes',
                        boxes2: 'CameraInstance3DBoxes') -> Tensor:
        """Calculate height overlaps of two boxes.

        Note:
            This function calculates the height overlaps between ``boxes1`` and
            ``boxes2``, ``boxes1`` and ``boxes2`` should be in the same type.

        Args:
            boxes1 (:obj:`CameraInstance3DBoxes`): Boxes 1 contain N boxes.
            boxes2 (:obj:`CameraInstance3DBoxes`): Boxes 2 contain M boxes.

        Returns:
            Tensor: Calculated height overlap of the boxes.
        """
        assert isinstance(boxes1, CameraInstance3DBoxes)
        assert isinstance(boxes2, CameraInstance3DBoxes)

        boxes1_top_height = boxes1.top_height.view(-1, 1)
        boxes1_bottom_height = boxes1.bottom_height.view(-1, 1)
        boxes2_top_height = boxes2.top_height.view(1, -1)
        boxes2_bottom_height = boxes2.bottom_height.view(1, -1)

        # positive direction of the gravity axis
        # in cam coord system points to the earth
        heighest_of_bottom = torch.min(boxes1_bottom_height,
                                       boxes2_bottom_height)
        lowest_of_top = torch.max(boxes1_top_height, boxes2_top_height)
        overlaps_h = torch.clamp(heighest_of_bottom - lowest_of_top, min=0)
        return overlaps_h

    def convert_to(self,
                   dst: int,
                   rt_mat: Optional[Union[Tensor, np.ndarray]] = None,
                   correct_yaw: bool = False) -> 'BaseInstance3DBoxes':
        """Convert self to ``dst`` mode.

        Args:
            dst (int): The target Box mode.
            rt_mat (Tensor or np.ndarray, optional): The rotation and
                translation matrix between different coordinates.
                Defaults to None. The conversion from ``src`` coordinates to
                ``dst`` coordinates usually comes along the change of sensors,
                e.g., from camera to LiDAR. This requires a transformation
                matrix.
            correct_yaw (bool): Whether to convert the yaw angle to the target
                coordinate. Defaults to False.

        Returns:
            :obj:`BaseInstance3DBoxes`: The converted box of the same type in
            the ``dst`` mode.
        """
        from .box_3d_mode import Box3DMode

        # TODO: always set correct_yaw=True
        return Box3DMode.convert(
            box=self,
            src=Box3DMode.CAM,
            dst=dst,
            rt_mat=rt_mat,
            correct_yaw=correct_yaw)

    def points_in_boxes_part(
            self,
            points: Tensor,
            boxes_override: Optional[Tensor] = None) -> Tensor:
        """Find the box in which each point is.

        Args:
            points (Tensor): Points in shape (1, M, 3) or (M, 3), 3 dimensions
                are (x, y, z) in LiDAR or depth coordinate.
            boxes_override (Tensor, optional): Boxes to override `self.tensor`.
                Defaults to None.

        Returns:
            Tensor: The index of the first box that each point is in with shape
            (M, ). Default value is -1 (if the point is not enclosed by any
            box).
        """
        from .coord_3d_mode import Coord3DMode

        points_lidar = Coord3DMode.convert(points, Coord3DMode.CAM,
                                           Coord3DMode.LIDAR)
        if boxes_override is not None:
            boxes_lidar = boxes_override
        else:
            boxes_lidar = Coord3DMode.convert(
                self.tensor,
                Coord3DMode.CAM,
                Coord3DMode.LIDAR,
                is_point=False)

        box_idx = super().points_in_boxes_part(points_lidar, boxes_lidar)
        return box_idx

    def points_in_boxes_all(self,
                            points: Tensor,
                            boxes_override: Optional[Tensor] = None) -> Tensor:
        """Find all boxes in which each point is.

        Args:
            points (Tensor): Points in shape (1, M, 3) or (M, 3), 3 dimensions
                are (x, y, z) in LiDAR or depth coordinate.
            boxes_override (Tensor, optional): Boxes to override `self.tensor`.
                Defaults to None.

        Returns:
            Tensor: The index of all boxes in which each point is with shape
            (M, T).
        """
        from .coord_3d_mode import Coord3DMode

        points_lidar = Coord3DMode.convert(points, Coord3DMode.CAM,
                                           Coord3DMode.LIDAR)
        if boxes_override is not None:
            boxes_lidar = boxes_override
        else:
            boxes_lidar = Coord3DMode.convert(
                self.tensor,
                Coord3DMode.CAM,
                Coord3DMode.LIDAR,
                is_point=False)

        box_idx = super().points_in_boxes_all(points_lidar, boxes_lidar)
        return box_idx


# ------------------------------------- predict by feat -------------------------------
ConfigType = Union[ConfigDict, dict]
strides: Sequence[int] = [8, 16, 32, 64, 128]
use_direction_classifier: bool = True
pred_attrs = False
num_attrs: int = 9
attr_background_label = -1
cls_out_channels = 10
group_reg_dims: Sequence[int] = (
    2, 1, 3, 1, 2)
group_reg_dims = list(group_reg_dims)
bbox_code_size: int = 7
bbox_coder: ConfigType = dict(type='FCOS3DBBoxCoder', code_size=9)
bbox_coder['code_size'] = bbox_code_size
bbox_coder = TASK_UTILS.build(bbox_coder)
dir_offset: float = 0.7854  # pi/4


def select_single_mlvl(mlvl_tensors, batch_id, detach=True):
    """Extract a multi-scale single image tensor from a multi-scale batch
    tensor based on batch index.

    Note: The default value of detach is True, because the proposal gradient
    needs to be detached during the training of the two-stage model. E.g
    Cascade Mask R-CNN.

    Args:
        mlvl_tensors (list[Tensor]): Batch tensor for all scale levels,
           each is a 4D-tensor.
        batch_id (int): Batch index.
        detach (bool): Whether detach gradient. Default True.

    Returns:
        list[Tensor]: Multi-scale single image tensor.
    """
    assert isinstance(mlvl_tensors, (list, tuple))
    num_levels = len(mlvl_tensors)

    if detach:
        mlvl_tensor_list = [
            mlvl_tensors[i][batch_id].detach() for i in range(num_levels)
        ]
    else:
        mlvl_tensor_list = [
            mlvl_tensors[i][batch_id] for i in range(num_levels)
        ]
    return mlvl_tensor_list


def get_points(featmap_sizes: List[Tuple[int]],
               dtype: torch.dtype,
               device: torch.device,
               flatten: bool = False) -> List[Tuple[Tensor, Tensor]]:
    """Get points according to feature map sizes.
    Args:
        featmap_sizes (list[tuple]): Multi-level feature map sizes.
        dtype (torch.dtype): Type of points.
        device (torch.device): Device of points.
        flatten (bool): Whether to flatten the tensor.
            Defaults to False.
    Returns:
        list[tuple]: points of each image.
    """
    mlvl_points = []
    for i in range(len(featmap_sizes)):
        y, x = get_points_single(featmap_sizes[i], strides[i], dtype, device, flatten)
        points = torch.stack((x.reshape(-1) * strides[i], y.reshape(-1) * strides[i]),
                             dim=-1) + strides[i] // 2
        mlvl_points.append(points)
    return mlvl_points


def get_points_single(featmap_size: Tuple[int],
                      stride: int,
                      dtype: torch.dtype,
                      device: torch.device,
                      flatten: bool = False) -> Tuple[Tensor, Tensor]:
    """Get points of a single scale level.

    Args:
        featmap_size (tuple[int]): Single scale level feature map
            size.
        stride (int): Downsample factor of the feature map.
        dtype (torch.dtype): Type of points.
        device (torch.device): Device of points.
        flatten (bool): Whether to flatten the tensor.
            Defaults to False.

    Returns:
        tuple: points of each image.
    """
    h, w = featmap_size
    x_range = torch.arange(w, dtype=dtype, device=device)
    y_range = torch.arange(h, dtype=dtype, device=device)
    y, x = torch.meshgrid(y_range, x_range)
    if flatten:
        y = y.flatten()
        x = x.flatten()
    return y, x


def convert_nested_list_to_tensors(data):
    if isinstance(data, list):
        return [convert_nested_list_to_tensors(x) for x in data]
    elif isinstance(data, np.ndarray):
        return torch.from_numpy(data)
    elif data is None:
        return None
    else:
        raise TypeError(f"Unsupported type in prediction output: {type(data)}")


@array_converter(apply_to=('boxes_xywhr',))
def xywhr2xyxyr(
        boxes_xywhr: Union[Tensor, np.ndarray]) -> Union[Tensor, np.ndarray]:
    """Convert a rotated boxes in XYWHR format to XYXYR format.

    Args:
        boxes_xywhr (Tensor or np.ndarray): Rotated boxes in XYWHR format.

    Returns:
        Tensor or np.ndarray: Converted boxes in XYXYR format.
    """
    boxes = torch.zeros_like(boxes_xywhr)
    half_w = boxes_xywhr[..., 2] / 2
    half_h = boxes_xywhr[..., 3] / 2

    boxes[..., 0] = boxes_xywhr[..., 0] - half_w
    boxes[..., 1] = boxes_xywhr[..., 1] - half_h
    boxes[..., 2] = boxes_xywhr[..., 0] + half_w
    boxes[..., 3] = boxes_xywhr[..., 1] + half_h
    boxes[..., 4] = boxes_xywhr[..., 4]
    return boxes


def predict_by_feat(cls_scores: List[Tensor],
                    bbox_preds: List[Tensor],
                    dir_cls_preds: List[Tensor],
                    attr_preds: List[Tensor],
                    centernesses: List[Tensor],
                    batch_img_metas: Optional[List[dict]] = None,
                    cfg: Optional[Dict[str, Any]] = None,
                    rescale: bool = False) -> List[Dict[str, Tensor]]:
    """Transform network output for a batch into bbox predictions.

    Args:
        cls_scores (list[Tensor]): Box scores for each scale level
            Has shape (N, num_points * num_classes, H, W)
        bbox_preds (list[Tensor]): Box energies / deltas for each scale
            level with shape (N, num_points * 4, H, W)
        dir_cls_preds (list[Tensor]): Box scores for direction class
            predictions on each scale level, each is a 4D-tensor,
            the channel number is num_points * 2. (bin = 2)
        attr_preds (list[Tensor]): Attribute scores for each scale level
            Has shape (N, num_points * num_attrs, H, W)
        centernesses (list[Tensor]): Centerness for each scale level with
            shape (N, num_points * 1, H, W)
        batch_img_metas (list[dict]): Meta information of each image, e.g.,
            image size, scaling factor, etc.
        cfg (ConfigDict, optional): Test / postprocessing
            configuration, if None, test_cfg would be used.
            Defaults to None.
        rescale (bool): If True, return boxes in original image space.
            Defaults to False.

    Returns:
        list[:obj:`InstanceData`]: Object detection results of each image
        after the post process. Each item usually contains following keys.

            - scores_3d (Tensor): Classification scores, has a shape
                (num_instance, )
            - labels_3d (Tensor): Labels of bboxes, has a shape
                (num_instances, ).
            - bboxes_3d (Tensor): Contains a tensor with shape
                (num_instances, C), where C >= 7.
    """
    assert len(cls_scores) == len(bbox_preds) == len(dir_cls_preds) == \
           len(centernesses) == len(attr_preds)
    num_levels = len(cls_scores)

    featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]

    # TODO: refactor using prior_generator
    mlvl_points = get_points(featmap_sizes, bbox_preds[0].dtype,
                             bbox_preds[0].device)

    result_list = []
    for img_id in range(len(batch_img_metas)):
        img_meta = batch_img_metas[img_id]
        cls_score_list = select_single_mlvl(cls_scores, img_id)
        bbox_pred_list = select_single_mlvl(bbox_preds, img_id)
        if use_direction_classifier:
            dir_cls_pred_list = select_single_mlvl(dir_cls_preds, img_id)
        else:
            dir_cls_pred_list = [
                cls_scores[i][img_id].new_full(
                    [2, *cls_scores[i][img_id].shape[1:]], 0).detach()
                for i in range(num_levels)
            ]

        if pred_attrs:
            attr_pred_list = select_single_mlvl(attr_preds, img_id)
        else:
            attr_pred_list = [
                cls_scores[i][img_id].new_full(
                    [num_attrs, *cls_scores[i][img_id].shape[1:]],
                    attr_background_label).detach()
                for i in range(num_levels)
            ]
        # breakpoint()
        centerness_pred_list = select_single_mlvl(centernesses, img_id)
        results = _predict_by_feat_single(
            cls_score_list=cls_score_list,
            bbox_pred_list=bbox_pred_list,
            dir_cls_pred_list=dir_cls_pred_list,
            attr_pred_list=attr_pred_list,
            centerness_pred_list=centerness_pred_list,
            mlvl_points=mlvl_points,
            img_meta=img_meta,
            cfg=cfg,
            rescale=rescale)
        result_list.append(results)
    result_list_2d = None  #
    return result_list, result_list_2d


def _predict_by_feat_single(cls_score_list: List[Tensor],
                            bbox_pred_list: List[Tensor],
                            dir_cls_pred_list: List[Tensor],
                            attr_pred_list: List[Tensor],
                            centerness_pred_list: List[Tensor],
                            mlvl_points: Tensor,
                            img_meta: dict,
                            cfg: ConfigType,
                            rescale: bool = False) -> InstanceData:
    """Transform outputs for a single batch item into bbox predictions.

    Args:
        cls_scores (list[Tensor]): Box scores for a single scale level
            Has shape (num_points * num_classes, H, W).
        bbox_preds (list[Tensor]): Box energies / deltas for a single scale
            level with shape (num_points * bbox_code_size, H, W).
        dir_cls_preds (list[Tensor]): Box scores for direction class
            predictions on a single scale level with shape
            (num_points * 2, H, W)
        attr_preds (list[Tensor]): Attribute scores for each scale level
            Has shape (N, num_points * num_attrs, H, W)
        centernesses (list[Tensor]): Centerness for a single scale level
            with shape (num_points, H, W).
        mlvl_points (list[Tensor]): Box reference for a single scale level
            with shape (num_total_points, 2).
        img_meta (dict): Metadata of input image.
        cfg (mmengine.Config): Test / postprocessing configuration,
            if None, test_cfg would be used.
        rescale (bool): If True, return boxes in original image space.

    Returns:
        :obj:`InstanceData`: 3D Detection results of each image
        after the post process.
        Each item usually contains following keys.

            - scores_3d (Tensor): Classification scores, has a shape
                (num_instance, )
            - labels_3d (Tensor): Labels of bboxes, has a shape
                (num_instances, ).
            - bboxes_3d (Tensor): Contains a tensor with shape
                (num_instances, C), where C >= 7.
    """
    view = np.array(img_meta['cam2img'])
    scale_factor = img_meta['scale_factor']
    cfg = test_cfg if cfg is None else cfg
    assert len(cls_score_list) == len(bbox_pred_list) == len(mlvl_points)
    mlvl_centers_2d = []
    mlvl_bboxes = []
    mlvl_scores = []
    mlvl_dir_scores = []
    mlvl_attr_scores = []
    mlvl_centerness = []

    for cls_score, bbox_pred, dir_cls_pred, attr_pred, centerness, \
            points in zip(cls_score_list, bbox_pred_list,
                          dir_cls_pred_list, attr_pred_list,
                          centerness_pred_list, mlvl_points):
        assert cls_score.size()[-2:] == bbox_pred.size()[-2:]
        scores = cls_score.permute(1, 2, 0).reshape(
            -1, cls_out_channels).sigmoid()
        dir_cls_pred = dir_cls_pred.permute(1, 2, 0).reshape(-1, 2)
        dir_cls_score = torch.max(dir_cls_pred, dim=-1)[1]
        attr_pred = attr_pred.permute(1, 2, 0).reshape(-1, num_attrs)
        attr_score = torch.max(attr_pred, dim=-1)[1]
        centerness = centerness.permute(1, 2, 0).reshape(-1).sigmoid()
        bbox_pred = bbox_pred.permute(1, 2,
                                      0).reshape(-1,
                                                 sum(group_reg_dims))
        bbox_pred = bbox_pred[:, :bbox_code_size]
        nms_pre = cfg.get('nms_pre', -1)
        if nms_pre > 0 and scores.shape[0] > nms_pre:
            max_scores, _ = (scores * centerness[:, None]).max(dim=1)
            _, topk_inds = max_scores.topk(nms_pre)
            points = points[topk_inds, :]
            bbox_pred = bbox_pred[topk_inds, :]
            scores = scores[topk_inds, :]
            dir_cls_pred = dir_cls_pred[topk_inds, :]
            centerness = centerness[topk_inds]
            dir_cls_score = dir_cls_score[topk_inds]
            attr_score = attr_score[topk_inds]
        # change the offset to actual center predictions
        bbox_pred[:, :2] = points - bbox_pred[:, :2]
        if rescale:
            bbox_pred[:, :2] /= bbox_pred[:, :2].new_tensor(scale_factor)
        pred_center2d = bbox_pred[:, :3].clone()
        bbox_pred[:, :3] = points_img2cam(bbox_pred[:, :3], view)
        mlvl_centers_2d.append(pred_center2d)
        mlvl_bboxes.append(bbox_pred)
        mlvl_scores.append(scores)
        mlvl_dir_scores.append(dir_cls_score)
        mlvl_attr_scores.append(attr_score)
        mlvl_centerness.append(centerness)

    mlvl_centers_2d = torch.cat(mlvl_centers_2d)
    mlvl_bboxes = torch.cat(mlvl_bboxes)
    mlvl_dir_scores = torch.cat(mlvl_dir_scores)

    # change local yaw to global yaw for 3D nms
    cam2img = mlvl_centers_2d.new_zeros((4, 4))
    cam2img[:view.shape[0], :view.shape[1]] = \
        mlvl_centers_2d.new_tensor(view)
    mlvl_bboxes = bbox_coder.decode_yaw(mlvl_bboxes, mlvl_centers_2d,
                                        mlvl_dir_scores,
                                        dir_offset, cam2img)

    mlvl_bboxes_for_nms = xywhr2xyxyr(img_meta['box_type_3d'](
        mlvl_bboxes, box_dim=bbox_code_size,
        origin=(0.5, 0.5, 0.5)).bev)

    mlvl_scores = torch.cat(mlvl_scores)
    padding = mlvl_scores.new_zeros(mlvl_scores.shape[0], 1)
    # remind that we set FG labels to [0, num_class-1] since mmdet v2.0
    # BG cat_id: num_class
    mlvl_scores = torch.cat([mlvl_scores, padding], dim=1)
    mlvl_attr_scores = torch.cat(mlvl_attr_scores)
    mlvl_centerness = torch.cat(mlvl_centerness)
    # no scale_factors in box3d_multiclass_nms
    # Then we multiply it from outside
    mlvl_nms_scores = mlvl_scores * mlvl_centerness[:, None]
    results = box3d_multiclass_nms(mlvl_bboxes, mlvl_bboxes_for_nms,
                                   mlvl_nms_scores, cfg.score_thr,
                                   cfg.max_per_img, cfg, mlvl_dir_scores,
                                   mlvl_attr_scores)
    bboxes, scores, labels, _ = results
    # attrs = attrs.to(labels.dtype)  # change data type to int
    bboxes = img_meta['box_type_3d'](
        bboxes, box_dim=bbox_code_size, origin=(0.5, 0.5, 0.5))
    # Note that the predictions use origin (0.5, 0.5, 0.5)
    # Due to the ground truth centers_2d are the gravity center of objects
    # v0.10.0 fix inplace operation to the input tensor of cam_box3d
    # So here we also need to add origin=(0.5, 0.5, 0.5)

    results = InstanceData()
    results.bboxes_3d = bboxes
    results.scores_3d = scores
    results.labels_3d = labels
    if pred_attrs:
        results.attr_labels = attrs
    return results


def nms_bev(boxes: Tensor,
            scores: Tensor,
            thresh: float,
            pre_max_size: Optional[int] = None,
            post_max_size: Optional[int] = None) -> Tensor:
    """NMS function GPU implementation (for BEV boxes). The overlap of two
    boxes for IoU calculation is defined as the exact overlapping area of the
    two boxes. In this function, one can also set ``pre_max_size`` and
    ``post_max_size``.

    Args:
        boxes (Tensor): Input boxes with the shape of [N, 5]
            ([x1, y1, x2, y2, ry]).
        scores (Tensor): Scores of boxes with the shape of [N].
        thresh (float): Overlap threshold of NMS.
        pre_max_size (int, optional): Max size of boxes before NMS.
            Defaults to None.
        post_max_size (int, optional): Max size of boxes after NMS.
            Defaults to None.

    Returns:
        Tensor: Indexes after NMS.
    """
    assert boxes.size(1) == 5, 'Input boxes shape should be [N, 5]'
    order = scores.sort(0, descending=True)[1]
    if pre_max_size is not None:
        order = order[:pre_max_size]
    boxes = boxes[order].contiguous()
    scores = scores[order]

    # xyxyr -> back to xywhr
    # note: better skip this step before nms_bev call in the future
    boxes = torch.stack(
        ((boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2,
         boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1], boxes[:, 4]),
        dim=-1)

    keep = nms_rotated(boxes, scores, thresh)[1]
    keep = order[keep]
    if post_max_size is not None:
        keep = keep[:post_max_size]
    return keep


def box3d_multiclass_nms(
        mlvl_bboxes: Tensor,
        mlvl_bboxes_for_nms: Tensor,
        mlvl_scores: Tensor,
        score_thr: float,
        max_num: int,
        cfg: dict,
        mlvl_dir_scores: Optional[Tensor] = None,
        mlvl_attr_scores: Optional[Tensor] = None,
        mlvl_bboxes2d: Optional[Tensor] = None) -> Tuple[Tensor, ...]:
    num_classes = mlvl_scores.shape[1] - 1
    bboxes = []
    scores = []
    labels = []
    dir_scores_out = []
    nms_thr = cfg.get('nms_thr', cfg.get('iou_threshold', 0.5))
    use_rotate_nms = cfg.get('use_rotate_nms', True)
    for i in range(0, num_classes):
        cls_inds = mlvl_scores[:, i] > score_thr
        if not cls_inds.any():
            continue
        _scores = mlvl_scores[cls_inds, i]
        _bboxes_for_nms_cls = mlvl_bboxes_for_nms[cls_inds, :]  # Renamed to avoid conflict
        if use_rotate_nms:
            if _bboxes_for_nms_cls.shape[1] != 5:
                raise ValueError(f"Expected 5 columns for rotated NMS input, got {_bboxes_for_nms_cls.shape[1]}")
            # nms_bev expects x1y1x2y2r
            selected = nms_bev(_bboxes_for_nms_cls, _scores, nms_thr, post_max_size=None)
        else:
            from mmcv.ops import nms  # Keep import local if only used here
            if _bboxes_for_nms_cls.shape[1] < 4:  # mmcv.ops.nms expects x1y1x2y2 (no rotation)
                raise ValueError(
                    f"Expected at least 4 columns for standard NMS input, got {_bboxes_for_nms_cls.shape[1]}")
            selected = nms(_bboxes_for_nms_cls[:, :4].contiguous(), _scores.contiguous(), nms_thr)[1]

        _mlvl_bboxes_filtered = mlvl_bboxes[cls_inds, :]  # Renamed
        bboxes.append(_mlvl_bboxes_filtered[selected])
        scores.append(_scores[selected])
        cls_label = mlvl_bboxes.new_full((len(selected),), i, dtype=torch.long)
        labels.append(cls_label)

        if mlvl_dir_scores is not None:
            _mlvl_dir_scores_filtered = mlvl_dir_scores[cls_inds]
            dir_scores_out.append(_mlvl_dir_scores_filtered[selected])

    if bboxes:
        bboxes = torch.cat(bboxes, dim=0)
        scores = torch.cat(scores, dim=0)
        labels = torch.cat(labels, dim=0)
        if mlvl_dir_scores is not None:
            if dir_scores_out:
                dir_scores_out = torch.cat(dir_scores_out, dim=0)
            else:
                dir_scores_out = scores.new_zeros(
                    (0,) if not dir_scores_out or (len(dir_scores_out) > 0 and dir_scores_out[0].ndim == 1) else (0,
                                                                                                                  dir_scores_out[
                                                                                                                      0].shape[
                                                                                                                      1] if len(
                                                                                                                      dir_scores_out) > 0 else 1))

        if bboxes.shape[0] > max_num:
            _, inds = scores.sort(descending=True)
            inds = inds[:max_num]
            bboxes = bboxes[inds, :]
            labels = labels[inds]
            scores = scores[inds]
            if mlvl_dir_scores is not None and dir_scores_out.numel() > 0:
                dir_scores_out = dir_scores_out[inds]
    else:
        bboxes = mlvl_bboxes.new_zeros((0, mlvl_bboxes.size(-1)))
        scores = mlvl_scores.new_zeros((0,))
        labels = mlvl_scores.new_zeros((0,), dtype=torch.long)
        if mlvl_dir_scores is not None:
            dir_scores_out = mlvl_scores.new_zeros((0,))

    results = (bboxes, scores, labels)
    if mlvl_dir_scores is not None:
        results = results + (dir_scores_out,)

    return results


@array_converter(apply_to=('points', 'cam2img'))
def points_img2cam(
        points: Union[Tensor, np.ndarray],
        cam2img: Union[Tensor, np.ndarray]) -> Union[Tensor, np.ndarray]:
    """Project points in image coordinates to camera coordinates.

    Args:
        points (Tensor or np.ndarray): 2.5D points in 2D images with shape
            [N, 3], 3 corresponds with x, y in the image and depth.
        cam2img (Tensor or np.ndarray): Camera intrinsic matrix. The shape can
            be [3, 3], [3, 4] or [4, 4].

    Returns:
        Tensor or np.ndarray: Points in 3D space with shape [N, 3], 3
        corresponds with x, y, z in 3D space.
    """
    assert cam2img.shape[0] <= 4
    assert cam2img.shape[1] <= 4
    assert points.shape[1] == 3

    xys = points[:, :2]
    depths = points[:, 2].view(-1, 1)
    unnormed_xys = torch.cat([xys * depths, depths], dim=1)

    pad_cam2img = torch.eye(4, dtype=xys.dtype, device=xys.device)
    pad_cam2img[:cam2img.shape[0], :cam2img.shape[1]] = cam2img
    inv_pad_cam2img = torch.inverse(pad_cam2img).transpose(0, 1)

    # Do operation in homogeneous coordinates.
    num_points = unnormed_xys.shape[0]
    homo_xys = torch.cat([unnormed_xys, xys.new_ones((num_points, 1))], dim=1)
    points3D = torch.mm(homo_xys, inv_pad_cam2img)[:, :3]

    return points3D


# ------------------------------------- converting post-processed data to kitti format -------------------------------
def bbox2result_kitti(
        pred_dicts: List[dict],
        data_infos: List[int],
        class_names: List[str]) -> List[dict]:
    """Convert 3D detection results to kitti format for evaluation and test
    submission.
    Args:
        net_outputs (List[dict]): List of dict storing the inferenced
            bounding boxes and scores.
        class_names (List[str]): A list of class names.

    Returns:
        List[dict]: A list of dictionaries with the kitti format.
    """

    det_annos = []
    image_shape = data_infos['img_shape']
    sample_idx = data_infos['sample_idx']
    box_dict = convert_valid_bboxes(pred_dicts, data_infos)
    anno = {
        'name': [],
        'truncated': [],
        'occluded': [],
        'alpha': [],
        'bbox': [],
        'dimensions': [],
        'location': [],
        'rotation_y': [],
        'score': []
    }
    if len(box_dict['bbox']) > 0:
        box_2d_preds = box_dict['bbox']
        box_preds = box_dict['box3d_camera']
        scores = box_dict['scores']
        label_preds = box_dict['label_preds']

        for box, bbox, score, label in zip(
                box_preds, box_2d_preds, scores,
                label_preds):
            bbox[2:] = np.minimum(bbox[2:], image_shape[::-1])
            bbox[:2] = np.maximum(bbox[:2], [0, 0])
            anno['name'].append(class_names[int(label)])
            anno['truncated'].append(-1)
            anno['occluded'].append(-1)
            anno['alpha'].append(-np.arctan2(box[0], box[2]) + box[6])
            anno['bbox'].append(bbox)
            dims_lhw = box[3:6]
            dims_hwl = dims_lhw[[1, 2, 0]]
            anno['dimensions'].append(dims_hwl)
            anno['location'].append(box[:3])
            anno['rotation_y'].append(box[6])
            anno['score'].append(score)

        anno = {k: np.stack(v) for k, v in anno.items()}
    else:
        anno = {
            'name': np.array([]),
            'truncated': np.array([]),
            'occluded': np.array([]),
            'alpha': np.array([]),
            'bbox': np.zeros([0, 4]),
            'dimensions': np.zeros([0, 3]),
            'location': np.zeros([0, 3]),
            'rotation_y': np.array([]),
            'score': np.array([]),
        }

    anno['sample_idx'] = np.array(
        [sample_idx] * len(anno['score']), dtype=np.int64)

    det_annos.append(anno)

    return det_annos


def convert_valid_bboxes(box_dict: dict, info: dict) -> dict:
    """Convert the predicted boxes into valid ones.

    Args:
        box_dict (dict): Box dictionaries to be converted.

            - bboxes_3d (:obj:`BaseInstance3DBoxes`): 3D bounding boxes.
            - scores_3d (Tensor): Scores of boxes.
            - labels_3d (Tensor): Class labels of boxes.
        info (dict): Data info.

    Returns:
        dict: Valid predicted boxes.

        - bbox (np.ndarray): 2D bounding boxes.
        - box3d_camera (np.ndarray): 3D bounding boxes in
          camera coordinate.
        - scores (np.ndarray): Scores of boxes.
        - label_preds (np.ndarray): Class label predictions.
        - sample_idx (int): Sample index.
    """
    # TODO: refactor this function
    box_preds = box_dict['bboxes_3d']
    scores = box_dict['scores_3d']
    labels = box_dict['labels_3d']
    sample_idx = info['sample_idx']
    box_preds.limit_yaw(offset=0.5, period=np.pi * 2)

    if len(box_preds) == 0:
        return dict(
            bbox=np.zeros([0, 4]),
            box3d_camera=np.zeros([0, 7]),
            box3d_lidar=np.zeros([0, 7]),
            scores=np.zeros([0]),
            label_preds=np.zeros([0, 4]),
            sample_idx=sample_idx)
    P2 = np.array(info['cam2img']).astype(np.float32)
    img_shape = info['img_shape']
    P2 = box_preds.tensor.new_tensor(P2)
    box_preds_camera = box_preds

    box_corners = box_preds_camera.corners
    box_corners_in_image = points_cam2img(box_corners, P2)
    # box_corners_in_image: [N, 8, 2]
    minxy = torch.min(box_corners_in_image, dim=1)[0]
    maxxy = torch.max(box_corners_in_image, dim=1)[0]
    box_2d_preds = torch.cat([minxy, maxxy], dim=1)
    # Post-processing
    # check box_preds_camera
    image_shape = box_preds.tensor.new_tensor(img_shape)
    valid_cam_inds = ((box_2d_preds[:, 0] < image_shape[1]) &
                      (box_2d_preds[:, 1] < image_shape[0]) &
                      (box_2d_preds[:, 2] > 0) & (box_2d_preds[:, 3] > 0))
    valid_inds = valid_cam_inds

    if valid_inds.sum() > 0:
        return dict(
            bbox=box_2d_preds[valid_inds, :].numpy(),
            pred_box_type_3d=type(box_preds),
            box3d_camera=box_preds_camera[valid_inds].numpy(),
            scores=scores[valid_inds].numpy(),
            label_preds=labels[valid_inds].numpy(),
            sample_idx=sample_idx)
    else:
        return dict(
            bbox=np.zeros([0, 4]),
            pred_box_type_3d=type(box_preds),
            box3d_camera=np.zeros([0, 7]),
            scores=np.zeros([0]),
            label_preds=np.zeros([0]),
            sample_idx=sample_idx)


def points_cam2img(points_3d: Union[Tensor, np.ndarray],
                   proj_mat: Union[Tensor, np.ndarray],
                   with_depth: bool = False) -> Union[Tensor, np.ndarray]:
    """Project points in camera coordinates to image coordinates.

    Args:
        points_3d (Tensor or np.ndarray): Points in shape (N, 3).
        proj_mat (Tensor or np.ndarray): Transformation matrix between
            coordinates.
        with_depth (bool): Whether to keep depth in the output.
            Defaults to False.

    Returns:
        Tensor or np.ndarray: Points in image coordinates with shape [N, 2] if
        ``with_depth=False``, else [N, 3].
    """
    points_shape = list(points_3d.shape)
    points_shape[-1] = 1

    assert len(proj_mat.shape) == 2, \
        'The dimension of the projection matrix should be 2 ' \
        f'instead of {len(proj_mat.shape)}.'
    d1, d2 = proj_mat.shape[:2]
    assert (d1 == 3 and d2 == 3) or (d1 == 3 and d2 == 4) or \
           (d1 == 4 and d2 == 4), 'The shape of the projection matrix ' \
                                  f'({d1}*{d2}) is not supported.'
    if d1 == 3:
        proj_mat_expanded = torch.eye(
            4, device=proj_mat.device, dtype=proj_mat.dtype)
        proj_mat_expanded[:d1, :d2] = proj_mat
        proj_mat = proj_mat_expanded

    # previous implementation use new_zeros, new_one yields better results
    points_4 = torch.cat([points_3d, points_3d.new_ones(points_shape)], dim=-1)

    point_2d = points_4 @ proj_mat.T
    point_2d_res = point_2d[..., :2] / point_2d[..., 2:3]

    if with_depth:
        point_2d_res = torch.cat([point_2d_res, point_2d[..., 2:3]], dim=-1)

    return point_2d_res


# ------------------------------------- save onnx results as kitti txt files -------------------------------
def save_kiiti_to_txt(all_results_with_paths: List[Tuple[str, Dict]], output_path: str):
    with open(output_path, 'w') as f:
        for img_path, det_anno in track_iter_progress(all_results_with_paths):
            sample_idx = det_anno['sample_idx'][0] if len(det_anno.get('sample_idx', [])) > 0 else -1
            # sample_idx = det_anno['sample_idx'][0] if det_anno['sample_idx'].size > 0 else -1

            f.write(f"# --- SAMPLE INDEX: {sample_idx} ---\n")
            f.write(f"# IMAGE PATH: {img_path}\n")
            num_dets = len(det_anno['name'])
            if num_dets == 0:
                f.write("# (No detections)\n\n")
            else:
                for i in range(num_dets):
                    line = f"{det_anno['name'][i]} " \
                           f"{det_anno['truncated'][i]:.2f} " \
                           f"{det_anno['occluded'][i]} " \
                           f"{det_anno['alpha'][i]:.4f} " \
                           f"{det_anno['bbox'][i, 0]:.2f} " \
                           f"{det_anno['bbox'][i, 1]:.2f} " \
                           f"{det_anno['bbox'][i, 2]:.2f} " \
                           f"{det_anno['bbox'][i, 3]:.2f} " \
                           f"{det_anno['dimensions'][i, 0]:.3f} " \
                           f"{det_anno['dimensions'][i, 1]:.3f} " \
                           f"{det_anno['dimensions'][i, 2]:.3f} " \
                           f"{det_anno['location'][i, 0]:.3f} " \
                           f"{det_anno['location'][i, 1]:.3f} " \
                           f"{det_anno['location'][i, 2]:.3f} " \
                           f"{det_anno['rotation_y'][i]:.4f} " \
                           f"{det_anno['score'][i]:.6f}\n"
                    f.write(line)
                f.write("\n")
    print(f"Formatted results saved to {output_path}")


# ------------------------------------- save onnx results as metrics files -------------------------------
def parse_detection_file(input_filepath):
    """
    Parses the custom detection text file format.

    Args:
        input_filepath (str): Path to the input txt file.

    Returns:
        list: A list of tuples, where each tuple contains:
              (image_path (str), list_of_detection_dicts (list)).
              Returns an empty list if the file cannot be read or is malformed.
    """
    if not os.path.exists(input_filepath):
        print(f"Error: Input file not found at {input_filepath}")
        return []

    all_results = []
    current_image_path = None
    current_detections = []
    keys = ['name', 'truncated', 'occluded', 'alpha',
            'bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2',
            'dim_h', 'dim_w', 'dim_l',
            'loc_x', 'loc_y', 'loc_z',
            'rotation_y', 'score']

    try:
        with open(input_filepath, 'r') as f:
            line_number = 0
            sample_idx = -1
            for line_content in f:
                line_number += 1
                line = line_content.strip()
                if not line:
                    continue

                if line.startswith('# --- SAMPLE INDEX:'):
                    try:
                        idx = int(line.split(':')[1].split()[0])
                    except (IndexError, ValueError) as e:
                        print(f"Error parsing sample index on line {line_number}: {line}")
                        idx = -1
                    if current_image_path is not None:
                        all_results.append((current_image_path, current_detections))
                    sample_idx = idx
                    current_image_path = None
                    current_detections = []

                elif line.startswith('# IMAGE PATH:'):
                    if current_image_path is not None and current_detections:
                        all_results.append((current_image_path, current_detections))

                    path_parts = line.split('# IMAGE PATH: ', 1)
                    if len(path_parts) > 1:
                        current_image_path = path_parts[1].strip()
                        current_detections = []
                    else:
                        print(f"Warning: Malformed IMAGE PATH line {line_number}: '{line_content.strip()}'")
                        current_image_path = None

                elif current_image_path:
                    # This block is reached if current_image_path is set, and the line is not
                    # a '# --- SAMPLE INDEX:' or '# IMAGE PATH:' line.
                    # It should be a data line. We also ensure it's not a general comment.
                    if line.startswith('#'):
                        # This is a comment line (e.g., "# Some other comment") within a sample's data section. Skip it.
                        continue

                    parts = line.split()
                    if len(parts) == len(keys):
                        try:
                            detection = {
                                'name': parts[0],
                                'truncated': float(parts[1]),
                                'occluded': int(parts[2]),
                                'alpha': float(parts[3]),
                                'bbox': [float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])],
                                'dimensions': [float(parts[8]), float(parts[9]), float(parts[10])],
                                'location': [float(parts[11]), float(parts[12]), float(parts[13])],
                                'rotation_y': float(parts[14]),
                                'score': float(parts[15]),
                                'sample_idx': sample_idx,
                            }
                            current_detections.append(detection)
                        except ValueError as e:
                            print(
                                f"Warning: Could not parse data values on line {line_number}: '{line_content.strip()}'. Error: {e}")

                    else:
                        print(
                            f"Warning: Skipping malformed data line {line_number} for image {current_image_path}: '{line_content.strip()}' (expected {len(keys)} parts, got {len(parts)})")

            if current_image_path is not None:
                all_results.append((current_image_path, current_detections))

    except FileNotFoundError:
        print(f"Error: Input file disappeared or became unreadable during processing: {input_filepath}")
        return []
    except Exception as e:
        print(f"An unexpected error occurred during parsing: {e}")
        import traceback
        traceback.print_exc()
        return []

    return all_results


def format_output(results_data):
    """
    Formats the parsed data into the desired output string format.

    Args:
        results_data (list): The list of tuples returned by parse_detection_file.

    Returns:
        str: The formatted string.
    """
    output_lines = ["=== Combined Detection Results ==="]
    output_lines.append("")

    for image_path, detections in results_data:
        output_lines.append(f"=== Detections for Image: {image_path} ===")
        output_lines.append(f"  > Final number of detections: {len(detections)}")
        output_lines.append("")
        output_lines.append("--- Detections ---")
        formatted_detections = pprint.pformat(detections, indent=1, width=80)
        output_lines.append(formatted_detections)
        output_lines.append("")

    return "\n".join(output_lines)


def save_onnx_for_metrics(input_file, output_file):
    parsed_data = parse_detection_file(input_file)
    if parsed_data:
        formatted_output = format_output(parsed_data)
        try:
            with open(output_file, 'w') as f_out:
                f_out.write(formatted_output)
            print(f"\nStructural output also saved to: {output_file}")
        except Exception as e:
            print(f"\nError saving formatted output to {output_file}: {e}")
    else:
        print("No data was parsed or the input file was empty.")


# ------------------------------------- parse_args -------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description='FCOS3D ONNX Inference with Postprocessing')
    parser.add_argument('--config', default=ONNX_COMPATIBLE_CONFIG_PATH, help='Path to the model config file')
    parser.add_argument('--pkl', default=DEFAULT_KITTI_GT_PKL, help='Path to KITTI info pickle')
    parser.add_argument('--data-root', default=DEFAULT_DATA_ROOT, help='Root directory for dataset images')
    parser.add_argument('--onnx-model', default=ONNX_MODEL_PATH, help='Path to the ONNX model file')
    parser.add_argument('--onnx-raw-preds-dir', default=DEFAULT_ONNX_RAW_PREDS_DIR,
                        help='Directory to save ONNX raw prediction NPY files')
    parser.add_argument('--onnx-output-txt', default=DEFAULT_ONNX_OUTPUT_TXT_FILE,
                        help='Output text file for formatted ONNX results')
    parser.add_argument('--onnx_output_txt_structural', default=DEFAULT_ONNX_OUTPUT_TXT_FILE_STRUCTURAL,
                        help='Output text file for formatted ONNX results')
    parser.add_argument('--input-height', type=int, default=900,
                        help="Target input height for ONNX model (used by preprocess)")
    parser.add_argument('--input-width', type=int, default=1600,
                        help="Target input width for ONNX model (used by preprocess)")
    parser.add_argument('--device', default=DEVICE, help='Device for post-processing PyTorch ops (e.g., cuda:0 or cpu)')
    parser.add_argument('--pred-attrs', action='store_true',
                        help='Set if the model predicts attributes and they are in the ONNX output')
    parser.add_argument('--num-samples', type=int, default=-1, help='Limit number of samples to run (default: all)')
    parser.add_argument('--score_thr', type=int, default=0.1, help='Limit number of samples to run (default: all)')
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    onnx_raw_preds_save_dir = args.onnx_raw_preds_dir
    os.makedirs(onnx_raw_preds_save_dir, exist_ok=True)
    try:
        model_cfg = Config.fromfile(args.config)
    except Exception as e:
        print(f"Error loading model config file {args.config}: {e}")
        return
    try:
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        if args.device == 'cpu': providers = ['CPUExecutionProvider']
        ort_session = onnxruntime.InferenceSession(args.onnx_model, providers=providers)
    except Exception as e:
        print(f"Error loading ONNX model: {e}")
        import traceback
        traceback.print_exc()
        return
    try:
        gt_data = load(args.pkl)
        samples = gt_data.get('data_list', []) or gt_data.get('infos', [])
        if not samples: print(f"Error: No samples in {args.pkl}."); return
        if args.num_samples > 0:
            samples = samples[:args.num_samples]
    except Exception as e:
        print(f"Error loading pickle {args.pkl}: {e}")
        return
    num_fpn_levels = model_cfg.model.neck.num_outs
    onnx_singular_output_types = ['cls_score', 'bbox_pred', 'dir_cls_pred']
    if args.pred_attrs:
        onnx_singular_output_types.append('attr_pred')
    onnx_singular_output_types.append('centerness')
    onnx_flat_output_names = []
    for type_name in onnx_singular_output_types:
        for i in range(num_fpn_levels):
            onnx_flat_output_names.append(f"{type_name}_fpn{i}")
    all_onnx_results_with_paths = []
    num_errors = 0
    empty_anno_format = {
        'name': np.array([], dtype='<U10'),
        'truncated': np.array([], dtype=np.float64),
        'occluded': np.array([], dtype=np.int64),
        'alpha': np.array([], dtype=np.float64),
        'bbox': np.zeros((0, 4), dtype=np.float64),
        'dimensions': np.zeros((0, 3), dtype=np.float64),
        'location': np.zeros((0, 3), dtype=np.float64),
        'rotation_y': np.array([], dtype=np.float64),
        'score': np.array([], dtype=np.float64),
        'sample_idx': np.array([], dtype=np.int64)}

    for idx, sample in enumerate(track_iter_progress(samples)):
        current_img_meta = None
        img_path_for_error_msg = "UNKNOWN_PATH"
        current_empty_anno = empty_anno_format.copy()
        current_empty_anno['sample_idx'] = np.array([idx], dtype=np.int64)
        try:
            img_info = sample.get('image', None)
            if img_info is None:
                cam_key = 'CAM2'
                if 'images' in sample and cam_key in sample['images']:
                    img_info = sample['images'][cam_key]
                else:
                    all_onnx_results_with_paths.append((img_path_for_error_msg, current_empty_anno))
                    num_errors += 1
                    continue
            img_path_rel = img_info.get('img_path', '')
            if not img_path_rel:
                all_onnx_results_with_paths.append((img_path_for_error_msg, current_empty_anno))
                num_errors += 1
                continue
            img_path_for_error_msg = os.path.join(args.data_root, img_path_rel) if not os.path.isabs(
                img_path_rel) else img_path_rel
            cam_key_options = ['cam2img', 'cam_intrinsic', 'P2']
            cam_intr_key = next((k for k in cam_key_options if k in img_info), None)
            cam_intr_data = None
            if cam_intr_key:
                cam_intr_data = img_info[cam_intr_key]
            elif 'calib' in sample and 'P2' in sample['calib']:
                cam_intr_data = sample['calib']['P2']
            else:
                all_onnx_results_with_paths.append((img_path_for_error_msg, current_empty_anno))
                num_errors += 1
                continue
            cam2img_np = np.array(cam_intr_data, dtype=np.float32)
            preprocessed_data = preprocess_fcos_for_onnx(img_path_for_error_msg, cam2img_np, model_cfg,
                                                         args.input_height, args.input_width)
            # ------------------------------------- inference ---------------------------------------
            if preprocessed_data is None:
                all_onnx_results_with_paths.append((img_path_for_error_msg, current_empty_anno))
                num_errors += 1
                continue
            onnx_input_tensor_np = preprocessed_data['onnx_input']
            preprocessed_data['img_meta']['sample_idx'] = idx
            current_img_meta = [preprocessed_data['img_meta']]
            input_feed = {ort_session.get_inputs()[0].name: onnx_input_tensor_np}
            onnx_raw_outputs_flat_list_np = ort_session.run(None, input_feed)
            onnx_raw_outputs_flat_list_np = onnx_raw_outputs_flat_list_np[2:22]
            if len(onnx_raw_outputs_flat_list_np) != len(onnx_flat_output_names):
                all_onnx_results_with_paths.append((img_path_for_error_msg, current_empty_anno))
                num_errors += 1
                continue
            onnx_outputs_by_flat_name = dict(zip(onnx_flat_output_names, onnx_raw_outputs_flat_list_np))
            structured_predictions_for_npy_save = {}
            structured_predictions_for_postproc = {}
            pytorch_target_keys_plural = ['cls_scores', 'bbox_preds', 'dir_cls_preds', 'attr_preds', 'centernesses']
            onnx_singular_to_pytorch_plural_map = {
                'cls_score': 'cls_scores', 'bbox_pred': 'bbox_preds',
                'dir_cls_pred': 'dir_cls_preds', 'attr_pred': 'attr_preds',
                'centerness': 'centernesses'
            }
            for target_pytorch_key in pytorch_target_keys_plural:
                corresponding_onnx_singular_type = next(
                    (s_type for s_type, p_key in onnx_singular_to_pytorch_plural_map.items() if
                     p_key == target_pytorch_key), None)
                fpn_level_arrays = []
                is_active_type = corresponding_onnx_singular_type and corresponding_onnx_singular_type in onnx_singular_output_types
                if is_active_type:
                    for i in range(num_fpn_levels):
                        onnx_fpn_output_name = f"{corresponding_onnx_singular_type}_fpn{i}"
                        if onnx_fpn_output_name in onnx_outputs_by_flat_name:
                            raw_array = onnx_outputs_by_flat_name[onnx_fpn_output_name]
                            processed_array = raw_array[0] if raw_array.ndim == 4 and raw_array.shape[
                                0] == 1 else raw_array
                            fpn_level_arrays.append(processed_array)
                        else:
                            fpn_level_arrays.append(None)
                else:
                    fpn_level_arrays = [None] * num_fpn_levels  # Fill with None if type not active
                structured_predictions_for_npy_save[target_pytorch_key] = fpn_level_arrays
                structured_predictions_for_postproc[target_pytorch_key] = fpn_level_arrays
            # -------------------------------- save raw inference results --------------------------------
            base_name = os.path.splitext(os.path.basename(img_path_for_error_msg))[0]
            npy_filename = f"{base_name}_onnx_raw_{idx:06d}.npy"
            npy_save_path = os.path.join(onnx_raw_preds_save_dir, npy_filename)
            np.save(npy_save_path, structured_predictions_for_npy_save)
            # # ------------------------------------- post-process ---------------------------------------
            for key in ['cls_scores', 'bbox_preds', 'dir_cls_preds', 'attr_preds', 'centernesses']:
                structured_predictions_for_postproc[key] = [
                    torch.from_numpy(x).unsqueeze(0) if isinstance(x, np.ndarray)
                    else x.unsqueeze(0) if isinstance(x, torch.Tensor)
                    else None  # safely keep None
                    for x in structured_predictions_for_postproc[key]
                ]

            postprocessed_results = predict_by_feat(
                cls_scores=structured_predictions_for_postproc['cls_scores'],
                bbox_preds=structured_predictions_for_postproc['bbox_preds'],
                dir_cls_preds=structured_predictions_for_postproc['dir_cls_preds'],
                attr_preds=structured_predictions_for_postproc['attr_preds'],
                centernesses=structured_predictions_for_postproc['centernesses'],
                batch_img_metas=current_img_meta,
                cfg=model_cfg.model.test_cfg,
                rescale=True)

            # -------------------- prost-processed to kitti format -----------------------
            results_dict_list = []
            for result in postprocessed_results[0]:  # assuming batch of size 1 or more
                results_dict_list.append({
                    'bboxes_3d': result.bboxes_3d.to('cpu'),
                    'scores_3d': result.scores_3d.to('cpu'),
                    'labels_3d': result.labels_3d.to('cpu')
                })

            det_anno = bbox2result_kitti(results_dict_list[0], current_img_meta[0],
                                         CLASS_NAMES)  # assuming batch of size 1
            all_onnx_results_with_paths.append((img_path_for_error_msg, det_anno[0]))  # assuming batch of size 1
        except Exception as e_main_loop:
            print(f"\n--- Error processing sample {idx} (img: {img_path_for_error_msg}) with ONNX ---")
            import traceback
            traceback.print_exc()
            all_onnx_results_with_paths.append((img_path_for_error_msg, current_empty_anno))
            num_errors += 1
            continue
    if num_errors > 0: print(f"Encountered {num_errors} errors during ONNX processing.")
    if all_onnx_results_with_paths:
        try:
            # --------------------------  saving as txt format ------------------------------
            os.makedirs(os.path.dirname(args.onnx_output_txt), exist_ok=True)
            save_kiiti_to_txt(all_onnx_results_with_paths, args.onnx_output_txt)
            save_onnx_for_metrics(args.onnx_output_txt, args.onnx_output_txt_structural)
        except Exception as e_txt:
            print(f"Error saving formatted ONNX results to {args.onnx_output_txt}: {e_txt}")
    print("Script finished.")


if __name__ == "__main__":
    main()