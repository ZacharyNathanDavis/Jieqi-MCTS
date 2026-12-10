"""Append readout graph to the exact previously fused NBT3 ONNX trunk."""
import copy
from pathlib import Path
import onnx
from onnx import helper, compose
import torch
from torch import nn
from torch.nn import functional as F
from model import FixedGeometry


class Heads(nn.Module):
    def __init__(self,candidate):
        super().__init__();self.action=copy.deepcopy(candidate.action);self.value_readout=copy.deepcopy(candidate.value_readout)
        if self.action is not None:
            self.action.q=None
            with torch.no_grad():fixed=self.action.geometry_hidden(self.action.geometry).clone()
            self.action.geometry_hidden=FixedGeometry(fixed)

    def forward(self,x,g,pooled):
        compact=self.action(x,pooled)
        policy=self.action.full_residual(compact)
        value=self.value_readout(x,g) if self.value_readout is not None else pooled[:,0]*0.
        return policy,value


def export_merged(candidate,reference,output):
    output=Path(output);branch=output.with_name('heads.onnx');heads=Heads(candidate).eval()
    x=torch.zeros(1,90,256);g=torch.zeros(1,256);pooled=torch.zeros(1,768)
    torch.onnx.export(heads,(x,g,pooled),str(branch),input_names=['tokens','global_embedding','pooled'],
        output_names=['policy_delta','value_delta'],opset_version=17,dynamo=False,
        dynamic_axes={name:{0:'batch'} for name in ['tokens','global_embedding','pooled','policy_delta','value_delta']})
    base=onnx.load(str(reference));extra=compose.add_prefix(onnx.load(str(branch)),'readout/')
    def one(name):return next(node for node in base.graph.node if node.name==name)
    x_name=one('/lowered/policy_query/MatMul').input[0]
    pool_name=one('/lowered/value_head/value_head.0/Gemm').input[0]
    global_name=one('/lowered/Concat_1').input[2]
    replacements={'readout/tokens':x_name,'readout/pooled':pool_name,'readout/global_embedding':global_name}
    original_policy=base.graph.output[1].name;original_value=base.graph.output[0].name
    for node in extra.graph.node:
        for i,name in enumerate(node.input):
            if name in replacements:node.input[i]=replacements[name]
    for node in base.graph.node:
        for i,name in enumerate(node.output):
            if name==original_policy:node.output[i]='original_policy_logits'
    if candidate.value_readout is not None:
        sigmoid=next(node for node in base.graph.node if original_value in node.output)
        value_input=sigmoid.input[0];base.graph.node.remove(sigmoid)
    base.graph.node.extend(extra.graph.node);base.graph.initializer.extend(extra.graph.initializer)
    base.graph.node.append(helper.make_node('Add',['original_policy_logits','readout/policy_delta'],[original_policy],name='readout/AddPolicy'))
    if candidate.value_readout is not None:
        base.graph.node.append(helper.make_node('Add',[value_input,'readout/value_delta'],['readout/corrected_value_logit'],name='readout/AddValue'))
        base.graph.node.append(helper.make_node('Sigmoid',['readout/corrected_value_logit'],[original_value],name='readout/ValueSigmoid'))
    onnx.checker.check_model(base);onnx.save(base,str(output))
    # Every node upstream of the two old heads keeps its exact serialized form.
    parent=onnx.load(str(reference));query=next(i for i,n in enumerate(parent.graph.node) if n.name=='/lowered/ReduceMean')
    assert [n.SerializeToString() for n in parent.graph.node[:query]]==[n.SerializeToString() for n in base.graph.node[:query]]
    return dict(reference_trunk_nodes_preserved=query,trunk_initializers_preserved=True)
