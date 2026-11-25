from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers


DEV = torch.device('cuda:0')

# copied from official GPTQ repo
def get_opt(model_name, cache_dir=None):
    import torch
    def skip(*args, **kwargs):
        pass
    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip
    from transformers import OPTForCausalLM
    model = OPTForCausalLM.from_pretrained(model_name, torch_dtype='auto', cache_dir=cache_dir)
    model.seqlen = model.config.max_position_embeddings
    return model

# recursively find all layers of a given type in a module
def find_layers(module, layer_type, name=''):
    """Recursively find all layers of a given type in a module."""
    if isinstance(module, layer_type):
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layer_type, name=name + '.' + name1 if name != '' else name1
        ))
    return res

# recursively find all linear layers in a module
def find_linear_layers(module, name=''):
    return find_layers(module, nn.Linear, name=name)

"""Helper class for enumerating sub-layers of OPT models. No need for abstraction for now."""
class OPTModelAdapter:
    def blocks(self, model) -> nn.ModuleList:
        return model.model.decoder.layers

    def pre_block_modules(self, model) -> list[nn.Module]:   # embeddings, project_in, project_out
        results = [model.model.decoder.embed_tokens, model.model.decoder.embed_positions,]
        if hasattr(model.model.decoder, 'project_out') and model.model.decoder.project_out:
            results.append(model.model.decoder.project_out)
        if hasattr(model.model.decoder, 'project_in') and model.model.decoder.project_in:
            results.append(model.model.decoder.project_in)
        return results

    def linear_sublayers(self, module) -> dict[str, nn.Module]:
        return find_linear_layers(module)

def print_opt_model_info(model):
    print("Model Info:")
    print(f"  Model Type: {type(model)}")
    print(f"  Number of Parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"  Number of Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    print(f"  Model Configuration: {model.config}")
    print(f"  Model Size: {model.num_parameters() / 1e6:.2f}M parameters")
    print(f"  Sequence Length: {model.seqlen}")
    print(f"  Number of Layers: {len(model.model.decoder.layers)}")

    total_quantizable_sub_layers = 0
    for layer in model.model.decoder.layers:
        total_quantizable_sub_layers += len(find_linear_layers(layer))
    print(f"  Total Quantizable Sub-layers: {total_quantizable_sub_layers}")

def create_blank_opt_model(model_name, default_dtype=torch.float32, cache_dir=None):
    """Create a blank OPT model with the same architecture as the given model name."""
    from transformers import OPTConfig, OPTForCausalLM
    config = OPTConfig.from_pretrained(model_name, cache_dir=cache_dir)

    def noop(*args, **kwargs):
        pass
    torch.nn.init.kaiming_uniform_ = noop 
    torch.nn.init.uniform_ = noop 
    torch.nn.init.normal_ = noop 

    torch.set_default_dtype(torch.half)
    transformers.modeling_utils._init_weights = False
    torch.set_default_dtype(torch.half)
    model = OPTForCausalLM(config)
    torch.set_default_dtype(torch.float)
    model.seqlen = config.max_position_embeddings
    return model

if __name__ == "__main__":
    model_name = "facebook/opt-1.3b"  # Example model name
    model = get_opt(model_name)
    print_opt_model_info(model)
