import os
from .utils import model_infer

def convert(model, input_dict, output_names, filename, opset_version=9):
    from torch.onnx import export
    import onnx
    from onnxsim.onnx_simplifier import simplify
    # from onnxsim import simplify
    import torch
    print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
    input_tensors = tuple(input_dict[k] for k in input_dict.keys())
    # duplicated_input = torch.stack(input_tensors, dim=0)
    print("output_names: ", output_names)
    export(
        model,
        input_tensors,
        # input_dict,
        filename,
        input_names=list(input_dict.keys()),
        output_names=output_names,
        opset_version=opset_version,
        #verbose=True,
        # enable_onnx_checker=True, # this argument is deprecated in the newer versions of pytorch
        # use_external_data_format=False, # this argument is deprecated in the newer versions of pytorch
    )
    model = onnx.load(filename)
    onnx.save(model, filename)
    onnx.save(model, str(filename).rsplit('.', 1)[0] + '_ori.onnx')
    print('simplify begin!', flush=True)
    # model_opt, check_ok = simplify(model)
    print('simplify end!', flush=True)
    # onnx.save(model_opt, filename)

def deploy_phase(
    model,
    model_file,
    phasename,
    batch_sizes,
    opset_version=9,
    outdir="tokestrel",
):
    print(">>>>>>>> infer", phasename)
    output_dict = model_file["output"]
    input_dict = model_file["input"]

    for m in model.modules():
        m.tokestrel = phasename
    #print("batch_sizes: ", batch_sizes)
    for k, v in input_dict.items():
        input_dict[k] = v[:batch_sizes.get(k, 1)]

    model_file["backend"] = "kestrel_onnx"
    model_file["net"] = f"{phasename}/model.onnx"
    phasename = os.path.join(outdir, phasename)
    os.makedirs(phasename, exist_ok=True)
    #print("---------------------------------------")
    #print("input_dict: ", input_dict)
    #print("\n")
    #print("output_dict: ", [output_dict[i].shape for i in output_dict])
    #print("------------------------------------------")
    convert(
        model,
        input_dict,
        list(output_dict.keys()),
        f"{phasename}/model.onnx",
        opset_version,
    )
    print('convert done!',flush=True)

def tokestrel(model, data, args, config):
    op_ver = args['op_ver']
    args['outdir'] = os.path.join(args['outdir'], 'tokestrel')
    os.makedirs(args['outdir'], exist_ok=True)

    outputs = model_infer(model, data, args['dup_i'], th=0.1)

    print('deploy phase begin!', flush=True)

    for i, phase in enumerate(outputs):
        print(f"phase: {phase}") # net
        print('#'*10 + 'i = {}, phase = {}'.format(i, phase), flush=True)
        deploy_phase(
            model,
            outputs[phase],
            phase,
            config.get("tokestrel", {}).get("batch_size", {}),
            op_ver,#11,
            outdir=args['outdir'],
        )
    print(f'deploy phase done (with opset version: {op_ver})!', flush=True)
    ret = {
        k: v.detach().cpu().numpy()
        for m in outputs.values() for k, v in m["output"].items()
    }
    # tar_model(outputs, args, config)
    return ret
