"""Explicit checkpoint architecture dispatch; unknown/malformed models fail closed."""
from train_cnn_v2_candidate import JieqiNet


def architecture_metadata(checkpoint):
    if checkpoint.get('architecture') == 'jieqi_nbt3_256x128_4x3_ff256_v1':
        import copy
        from jieqi_nbt3_network import ARCHITECTURE, CONFIG, validate_config
        validate_config(checkpoint.get('model_config'))
        dims = {key: CONFIG[key] for key in ('channels','blocks','policy_dim')}
        if any(checkpoint.get(key) != value for key,value in dims.items()):
            raise ValueError('NBT3 checkpoint dimensions disagree with config')
        return dict(**dims,architecture=ARCHITECTURE,model_config=copy.deepcopy(CONFIG))
    if checkpoint.get('architecture') == 'jieqi_nbt2_transformer_v1':
        import copy
        from jieqi_nbt_transformer import ARCHITECTURE, CONFIG, validate_config
        validate_config(checkpoint.get('model_config'))
        dims = {key: CONFIG[key] for key in ('channels', 'blocks', 'policy_dim')}
        if any(checkpoint.get(key) != value for key, value in dims.items()):
            raise ValueError('NBT2 checkpoint dimensions disagree with model_config')
        return dict(**dims, architecture=ARCHITECTURE, model_config=copy.deepcopy(CONFIG))
    result = {key: checkpoint.get(key, default) for key, default in
              [('channels', 128), ('blocks', 6), ('policy_dim', 32)]}
    architecture = checkpoint.get('architecture', 'jieqi_cnn_v2')
    if architecture != 'jieqi_cnn_v2':
        from jieqi_hybrid_network import ARCHITECTURE, CONFIG
        if architecture != ARCHITECTURE or checkpoint.get('model_config') != CONFIG:
            raise ValueError('unknown architecture or incompatible model_config')
        result.update(architecture=ARCHITECTURE, model_config=dict(CONFIG))
    return result


def load_checkpoint_model(checkpoint, device):
    metadata = architecture_metadata(checkpoint)
    dims = {k: metadata[k] for k in ('channels', 'blocks', 'policy_dim')}
    if metadata.get('architecture') == 'jieqi_nbt3_256x128_4x3_ff256_v1':
        from jieqi_nbt3_network import JieqiNBT3
        model = JieqiNBT3(metadata['model_config'])
    elif metadata.get('architecture') == 'jieqi_nbt2_transformer_v1':
        from jieqi_nbt_transformer import JieqiNBTTransformer
        model = JieqiNBTTransformer(metadata['model_config'])
    elif metadata.get('architecture'):
        from jieqi_hybrid_network import JieqiHybridNet
        model = JieqiHybridNet(**dims)
    else:
        model = JieqiNet(**dims)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model.to(device)


def prepare_checkpoint_export(model):
    """Apply architecture-specific lowering before ONNX export."""
    if getattr(model, 'architecture', None) == 'jieqi_nbt3_256x128_4x3_ff256_v1':
        from jieqi_nbt3_network import NBT3Export
        # Standard SDPA exports a TRT-friendly attention pattern. Keep the
        # 8100 inference contract; native training labels are still 2550.
        return NBT3Export(model,compact=False,sdpa_attention=True)
    if getattr(model, 'architecture', None) == 'jieqi_nbt2_transformer_v1':
        from nbt_inference_export import FrozenNBTExport
        return FrozenNBTExport(model, packed=True)
    return model


def export_checkpoint_model(model, output, device):
    from train_cnn_v2_candidate import export_policy_onnx
    export_policy_onnx(prepare_checkpoint_export(model), output, device)
