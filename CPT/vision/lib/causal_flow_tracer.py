import copy
import random

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class CausalFlowTracer(object):

    def __init__(self):
        self.traced_paths = {}

    def init_node(self):
        self.in_term1 = None
        self.in_term2 = None
        self.in_term3_list = None
        self.in_term4_list = None

    def trace_normal(self, model, inp):
        outputs = {"output": [], "output_k": [], "output_v": []}

        def hook_fn(module, input, output):
            outputs["output"].append(output.detach())
            outputs["output_k"].append([1])
            outputs["output_v"].append([1])

        forward_hooks = [block.register_forward_hook(hook_fn) for block in model.blocks]
        with torch.no_grad():
            logits = model(**inp)["logits"]
        for forward_hook in forward_hooks:
            forward_hook.remove()

        scores_normal = torch.softmax(logits, dim=1)[0]
        answer_t = torch.max(scores_normal, dim=0).indices.unsqueeze(0)

        self.feats_normal = copy.deepcopy(outputs["output"])
        self.feats_k_normal = copy.deepcopy(outputs["output_k"])
        self.feats_v_normal = copy.deepcopy(outputs["output_v"])
        self.scores_normal = copy.deepcopy(scores_normal)
        return answer_t

    def trace_corrupted(self, model, dataset, rand_seed=0, num_noise_sample=100, patch_size=16):
        torch.manual_seed(rand_seed)
        np.random.seed(rand_seed)
        random.seed(rand_seed)

        dataloader_for_corrupt = DataLoader(dataset, batch_size=num_noise_sample, shuffle=True)
        batch_images, _ = next(iter(dataloader_for_corrupt))

        B, C, H, W = batch_images.shape
        num_patches_w = W // patch_size
        total_patches = (H // patch_size) * num_patches_w
        patches = batch_images.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
        patches = patches.contiguous().view(B, C, -1, patch_size, patch_size)  # [B, C, num_patches, 16, 16]
        shuffle_indices = torch.randperm(B * total_patches)

        corrupted_images = torch.zeros_like(batch_images)
        for i in range(B):
            for p in range(total_patches):
                shuffle_idx = shuffle_indices[i * total_patches + p]
                src_batch_idx = shuffle_idx // total_patches
                src_patch_idx = shuffle_idx % total_patches
                h_idx = (p // num_patches_w) * patch_size
                w_idx = (p % num_patches_w) * patch_size
                corrupted_images[i, :, h_idx:h_idx + patch_size, w_idx:w_idx + patch_size] = \
                    patches[src_batch_idx, :, src_patch_idx]
        corrupted_images = corrupted_images.cuda()

        inputs_block = {"input": []}
        outputs = {"output": [], "output_k": [], "output_v": []}

        def make_hook_fn(block_idx):
            def hook_fn(module, input, output):
                if block_idx == 0:
                    inputs_block["input"].append(input[0].detach())
                outputs["output"].append(output.detach())
                outputs["output_k"].append([1])
                outputs["output_v"].append([1])
            return hook_fn

        forward_hooks = [block.register_forward_hook(make_hook_fn(i)) for i, block in enumerate(model.blocks)]
        with torch.no_grad():
            logits = model(pixel_values=corrupted_images)["logits"]
        for forward_hook in forward_hooks:
            forward_hook.remove()

        probs_corrupted = torch.softmax(logits, dim=1).mean(dim=0).unsqueeze(0)
        answer_t = torch.max(probs_corrupted, dim=0).indices

        self.feats_corrupted_init = copy.deepcopy(inputs_block["input"][0])
        self.feats_corrupted = copy.deepcopy(outputs["output"])
        self.feats_k_corrupted = copy.deepcopy(outputs["output_k"])
        self.feats_v_corrupted = copy.deepcopy(outputs["output_v"])
        self.scores_corrupted = copy.deepcopy(probs_corrupted)
        return answer_t


def get_lm_inp_mu_std(x, eps):
    mu = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    return mu, torch.sqrt(var + eps)


def make_layernorm2mm(x, layernorm_layer, prefix_mu=None, prefix_std=None):
    if (prefix_mu is None) | (prefix_std is None):
        mu, std = get_lm_inp_mu_std(x, eps=layernorm_layer.eps)
    else:
        mu, std = prefix_mu, prefix_std
    w_ = layernorm_layer.weight / std
    b = (-layernorm_layer.weight * mu / std + layernorm_layer.bias)
    return torch.diag_embed(w_), b


def ln_mm(x, W, b=None):
    out = (x.unsqueeze(-2) @ W.transpose(-1, -2)).squeeze(-2)
    if b is not None:
        out = out + b
    return out


def subsetidx2pathnodeidx(subsetidx, num_heads):
    target_idx_term1, target_idx_term2, target_idx_term3, target_idx_term4 = [], [], [], []
    for idx in list(subsetidx):
        if idx == 0:
            target_idx_term1.append(idx)
        elif idx == 1:
            target_idx_term2.append(idx - 1)
        elif (idx >= 2) & (idx < (2 + num_heads)):
            target_idx_term3.append(idx - 2)
        elif idx >= (2 + num_heads):
            target_idx_term4.append(idx - 2 - num_heads)

    other_idx_term1 = np.setdiff1d([0], target_idx_term1).tolist()
    other_idx_term2 = np.setdiff1d([0], target_idx_term2).tolist()
    other_idx_term3 = np.setdiff1d(np.arange(num_heads), target_idx_term3).tolist()
    other_idx_term4 = np.setdiff1d(np.arange(num_heads), target_idx_term4).tolist()
    return (target_idx_term1, target_idx_term2, target_idx_term3, target_idx_term4), \
        (other_idx_term1, other_idx_term2, other_idx_term3, other_idx_term4)


def path_level_intervention_forward(self, hidden_states, **kwargs):

    if getattr(self, "cpt_save_mode", False) and hasattr(self, "cpt_feats_corrupted_init"):
        hidden_states = copy.deepcopy(self.cpt_feats_corrupted_init)

    residual = hidden_states
    if isinstance(hidden_states, tuple):
        hidden_states = hidden_states[0]
    residual_in = copy.deepcopy(residual)

    hidden_states = self.norm1(hidden_states)
    attn_outputs, head_wise_attn_output = self.attn(hidden_states)
    attn_output = attn_outputs[0]
    outputs = attn_outputs[1:]
    residual = residual[0]
    hidden_states = attn_output + residual

    residual = copy.deepcopy(hidden_states.detach())
    ln2_mu, ln2_std = get_lm_inp_mu_std(copy.deepcopy(hidden_states.detach()), self.norm2.eps)
    W_ln_mlp, b_ln_mlp = make_layernorm2mm([], self.norm2, prefix_mu=ln2_mu, prefix_std=ln2_std)

    hidden_states_ln2 = self.norm2(hidden_states)
    feed_forward_hidden_states, gelu_input_states = self.mlp(hidden_states_ln2)
    D_a = torch.where(gelu_input_states.abs() > 1e-6,
                      nn.functional.gelu(gelu_input_states) / gelu_input_states,
                      torch.full_like(gelu_input_states, 0.5))
    hidden_states = residual + feed_forward_hidden_states
    org_output = copy.deepcopy(hidden_states)

    in_term1 = residual_in[0]
    in_term2 = self.mlp(ln_mm(residual_in[0], W_ln_mlp, b=None), custom_gelu=D_a, bias_divide=None, ignore_bias=True)[0]

    in_term3_list, in_term4_list = [], []
    for h_i in range(self.attn.num_heads):
        h_attn_out_proj = nn.functional.linear(
            head_wise_attn_output[:, h_i],
            weight=self.attn.proj.weight[:, self.attn.head_dim * h_i:self.attn.head_dim * (h_i + 1)],
            bias=self.attn.proj.bias / self.attn.num_heads)
        in_term3_list.append(h_attn_out_proj.unsqueeze(0))
        in_term4_i = self.mlp(ln_mm(copy.deepcopy(h_attn_out_proj.detach()), W_ln_mlp, b=None),
                              custom_gelu=D_a, bias_divide=None, ignore_bias=True)[0]
        in_term4_list.append(in_term4_i.unsqueeze(0))
    in_term3_list = torch.cat(in_term3_list, dim=0)
    in_term4_list = torch.cat(in_term4_list, dim=0)

    mlp_bias_term1 = ((b_ln_mlp @ self.mlp.fc1.weight.T) * D_a) @ self.mlp.fc2.weight.T
    mlp_bias_term2 = (self.mlp.fc1.bias * D_a) @ self.mlp.fc2.weight.T
    mlp_bias_term_all = mlp_bias_term1 + mlp_bias_term2 + self.mlp.fc2.bias
    in_term2 += (mlp_bias_term_all / (self.attn.num_heads + 1))
    in_term4_list += (mlp_bias_term_all / (self.attn.num_heads + 1)).unsqueeze(0)

    if getattr(self, "cpt_save_mode", False):
        self.cpt_flow_tracer.in_term1 = copy.deepcopy(in_term1)
        self.cpt_flow_tracer.in_term2 = copy.deepcopy(in_term2)
        self.cpt_flow_tracer.in_term3_list = copy.deepcopy(in_term3_list)
        self.cpt_flow_tracer.in_term4_list = copy.deepcopy(in_term4_list)
        self.cpt_flow_tracer.org_output = copy.deepcopy(org_output)

    trace_mode = getattr(self, "cpt_trace_mode", False)
    if trace_mode:
        target_idx_term, other_idx_term = subsetidx2pathnodeidx(self.cpt_curr_subset, self.attn.num_heads)
        if self.cpt_cond in ["path", "contingency"]:
            if len(target_idx_term[0]) == 0:
                in_term1 = copy.deepcopy(self.cpt_corrupted_feats.in_term1)
            if len(target_idx_term[1]) == 0:
                in_term2 = copy.deepcopy(self.cpt_corrupted_feats.in_term2)
            if len(other_idx_term[2]) != 0:
                in_term3_list[other_idx_term[2]] = copy.deepcopy(self.cpt_corrupted_feats.in_term3_list[other_idx_term[2]])
            if len(other_idx_term[3]) != 0:
                in_term4_list[other_idx_term[3]] = copy.deepcopy(self.cpt_corrupted_feats.in_term4_list[other_idx_term[3]])
        elif self.cpt_cond == "counterfactual":
            in_term1 = copy.deepcopy(self.cpt_corrupted_feats.in_term1)
            in_term2 = copy.deepcopy(self.cpt_corrupted_feats.in_term2)
            in_term3_list = copy.deepcopy(self.cpt_corrupted_feats.in_term3_list)
            in_term4_list = copy.deepcopy(self.cpt_corrupted_feats.in_term4_list)
        else:
            raise ValueError(self.cpt_cond)

    # Unfolded output
    hidden_states = in_term1 + in_term2 + torch.sum(in_term3_list, dim=0) + torch.sum(in_term4_list, dim=0)

    if trace_mode:
        if self.cpt_cond in ["path", "contingency"]:
            if sum(len(i) for i in other_idx_term) == 0:
                hidden_states = org_output
        elif self.cpt_cond == "counterfactual":
            hidden_states = copy.deepcopy(self.cpt_corrupted_feats.org_output)

    return (hidden_states,) + outputs[1:]


def custom_linear_forward(x, layer, bias_divide=1, ignore_bias=False):
    size_out = x.size()[:-1] + (layer.out_features,)
    x_reshaped = x.view(-1, x.size(-1))
    if ignore_bias:
        x = x_reshaped @ layer.weight.T + torch.zeros_like(layer.bias)
    else:
        x = x_reshaped @ layer.weight.T + layer.bias / bias_divide
    return x.view(size_out)


def custom_mlp_forward(self, hidden_states, custom_gelu=None, bias_divide=None, ignore_bias=False):
    if (bias_divide is None) & (ignore_bias is False):
        hidden_states = self.fc1(hidden_states)
    else:
        hidden_states = custom_linear_forward(hidden_states, self.fc1, bias_divide=bias_divide, ignore_bias=ignore_bias)
    gelu_input_states = copy.deepcopy(hidden_states.detach())
    if custom_gelu is None:
        hidden_states = self.act(hidden_states)
    else:
        hidden_states = hidden_states * custom_gelu
    if (bias_divide is None) & (ignore_bias is False):
        hidden_states = self.fc2(hidden_states)
    else:
        hidden_states = custom_linear_forward(hidden_states, self.fc2, bias_divide=bias_divide, ignore_bias=ignore_bias)
    hidden_states = self.drop2(hidden_states)
    return hidden_states, gelu_input_states


def _attn_core(self, x):
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = self.q_norm(q), self.k_norm(k)
    if self.fused_attn:
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)
    else:
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        x = self.attn_drop(attn) @ v
    return x, (B, N, C)


def custom_attn_forward(self, x, **kwargs):
    x, (B, N, C) = _attn_core(self, x)
    head_wise_attn_output = copy.deepcopy(x)
    x = self.proj_drop(self.proj(x.transpose(1, 2).reshape(B, N, C)))
    return (x, x, x), head_wise_attn_output


def org_attn_forward(self, x, **kwargs):
    x, (B, N, C) = _attn_core(self, x)
    x = self.proj_drop(self.proj(x.transpose(1, 2).reshape(B, N, C)))
    return (x, x, x), x


def org_mlp_forward(self, x):
    x = self.fc1(x)
    x = self.act(x)
    x = self.drop1(x)
    x = self.norm(x)
    x = self.fc2(x)
    return self.drop2(x)


def org_block_forward(self, x):
    x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))[1]))
    x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
    return x


def pass_block_forward(self, hidden_states, **kwargs):
    attn_outputs = (copy.deepcopy(self.cpt_feats_k_normal), copy.deepcopy(self.cpt_feats_v_normal))
    return (copy.deepcopy(self.cpt_feats_normal), attn_outputs)


def pass_corrupted_block_forward(self, hidden_states, **kwargs):
    attn_outputs = (copy.deepcopy(self.cpt_feats_k_corrupted), copy.deepcopy(self.cpt_feats_v_corrupted))
    return (copy.deepcopy(self.cpt_feats_corrupted), attn_outputs)


FORWARD_METHODS = {
    "org_block_forward": org_block_forward,
    "org_attn_forward": org_attn_forward,
    "org_mlp_forward": org_mlp_forward,
    "intervention_forward": path_level_intervention_forward,
    "custom_attn_forward": custom_attn_forward,
    "custom_mlp_forward": custom_mlp_forward,
    "pass_block_forward": pass_block_forward,
    "pass_corrupted_block_forward": pass_corrupted_block_forward,
}


def return_forward_method_dict(args=None):
    return FORWARD_METHODS
