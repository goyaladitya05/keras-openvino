import openvino as ov
import openvino.opset16 as ov_opset

from keras.src import tree
from keras.src.backend.common import standardize_dtype
from keras.src.export.openvino import collect_names
from keras_openvino.src.ops.core import OpenVINOKerasTensor
from keras_openvino.src.utils import OPENVINO_DTYPES


def flatten(structure):
    # `tree.flatten` sorts dict keys, the exported inputs keep their order.
    if isinstance(structure, dict):
        structure = list(structure.values())
    if isinstance(structure, (list, tuple)):
        return [leaf for s in structure for leaf in flatten(s)]
    return [structure]


def get_model_for_openvino_export(model, input_signature):
    def parameterize(spec):
        shape = [-1 if dim is None else dim for dim in spec.shape]
        dtype = OPENVINO_DTYPES[standardize_dtype(spec.dtype)]
        param = ov_opset.parameter(shape, dtype)
        return OpenVINOKerasTensor(param.output(0))

    params = tree.map_structure(parameterize, input_signature)
    outputs = model(*params)
    parameters = [p.output.get_node() for p in flatten(params)]
    results = [ov_opset.result(r.output) for r in tree.flatten(outputs)]
    for param, name in zip(parameters, collect_names(input_signature)):
        param.set_friendly_name(name)
        param.output(0).set_names({name})
    return ov.Model(results=results, parameters=parameters)
