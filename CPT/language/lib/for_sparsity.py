import numpy as np


def selected_module_gptxs(union_dict_, n_head, only_block=False):
    selected_module = []
    if only_block is False:
        selected_module.extend(['transformer.wte','transformer.wpe','transformer.drop','transformer.ln_f','lm_head'])
    selected_module_attn = []


    for key, value in union_dict_.items():
        mlp_key = [1] + list(np.arange(n_head + 2, n_head * 2 + 2))
        if any(x in value for x in mlp_key):
            selected_module.append(f'transformer.h.{key}.mlp')
            selected_module.append(f'transformer.h.{key}.ln_2')

        for i in range(n_head):
            attn_key = [i+2,i+2+n_head]
            if any(x in value for x in attn_key):
                selected_module_attn.append(f'transformer.h.{key}.attn')
                selected_module_attn.append(f'transformer.h.{key}.ln_1')
    return selected_module, selected_module_attn

def selected_module_pythia(union_dict_, n_head, only_block=False):
    selected_module = []
    if only_block is False:
        selected_module.extend(['model.gpt_neox.embed_in', 'model.gpt_neox.emb_dropout','model.gpt_neox.final_layer_norm','model.gpt_neox.rotary_emb','model.embed_out'])
    selected_module_attn = []


    for key, value in union_dict_.items():
        if any(x in value for x in [1]):
            selected_module.append(f'model.gpt_neox.layers.{key}.mlp')
            selected_module.append(f'model.gpt_neox.layers.{key}.post_mlp_dropout')
            selected_module_attn.append(f'model.gpt_neox.layers.{key}.post_attention_layernorm')
        for i in range(n_head):
            attn_key = list(np.arange(2,n_head+2))
            if any(x in value for x in attn_key):
                selected_module_attn.append(f'model.gpt_neox.layers.{key}.attention')
                selected_module_attn.append(f'model.gpt_neox.layers.{key}.input_layernorm')
                selected_module_attn.append(f'model.gpt_neox.layers.{key}.post_attention_dropout')
    return selected_module, selected_module_attn