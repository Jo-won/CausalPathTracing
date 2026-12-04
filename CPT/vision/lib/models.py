import torch


class ModelWrapper:

    def __init__(self, model):
        self.config = model.default_cfg

        class NestedModel(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model
                self.blocks = model.blocks
                self.patch_embed = getattr(model, 'patch_embed', None)

            def forward(self, **kwargs):
                if 'pixel_values' not in kwargs:
                    raise ValueError("ViT models expect pixel_values")
                output = self.model(kwargs['pixel_values'])
                if isinstance(output, tuple):
                    return {"logits": output[0]}
                return {"logits": output}

        self.model = NestedModel(model)

        for module in self.model.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.register_forward_pre_hook(self._handle_tuple_input)

    @staticmethod
    def _handle_tuple_input(module, inputs):
        if not inputs:
            return inputs
        if isinstance(inputs[0], tuple):
            return (inputs[0][0],)
        return (inputs[0],)

    def __call__(self, **kwargs):
        return self.model(**kwargs)
