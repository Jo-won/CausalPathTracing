import os
import json
import types
import random
import argparse

from lib.args import add_data_args, resolve_model_name

parser = argparse.ArgumentParser()
add_data_args(parser)
parser.add_argument('--result_folder', required=True, type=str)
parser.add_argument('--eval_idx', default=None, type=str)
parser.add_argument('--save_path', default=None, type=str)
args = parser.parse_args()
args.model = resolve_model_name(args.model)
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

import numpy as np
import torch
import timm
from fvcore.nn import FlopCountAnalysis
from torch.utils.data import DataLoader, Subset

from lib.utils import get_data, get_model, predict_from_input, predict_from_normal_and_noise_input
from lib.search_func import block_initializer, get_detailed_corrupted_flow_tracer_one_block
from lib.causal_flow_tracer import CausalFlowTracer, return_forward_method_dict

SAVE_JSON_NAME = "J_union_path.json"
NON_BLOCK_MODULES = ['patch_embed', 'pos_drop', 'patch_drop', 'norm_pre', 'norm', 'fc_norm', 'head_drop', 'head']


def load_paths():
    results_path = os.path.join(args.result_folder, "results")
    idx_filter = None
    if args.eval_idx is not None:
        idx_filter = set(int(i) for i in open(args.eval_idx).read().replace("\n", ",").split(",") if i.strip())
    paths = {}
    for curr_result in sorted(os.listdir(results_path)):
        idx = int(curr_result.split("R")[-1])
        if idx_filter is not None and idx not in idx_filter:
            continue
        json_path = os.path.join(results_path, curr_result, "C{:06d}.json".format(idx))
        if not os.path.isfile(json_path):
            continue
        with open(json_path) as f:
            path_data = json.load(f)
        curr = {}
        for block_idx, subsets in path_data.items():
            curr[int(block_idx)] = sorted(set().union(*[set(s) for s in subsets]))
        paths[idx] = curr
    return paths


def selected_modules_vit(curr_path, n_head):
    selected_module = list(NON_BLOCK_MODULES)
    selected_module_attn = []
    mlp_nodes = [1] + list(range(n_head + 2, 2 * n_head + 2))
    for key, value in curr_path.items():
        if any(x in value for x in mlp_nodes):
            selected_module += [f'blocks.{key}.{m}' for m in ['mlp', 'ls2', 'drop_path2', 'norm2']]
        for h in range(n_head):
            if any(x in value for x in [h + 2, h + 2 + n_head]):
                selected_module_attn += [f'blocks.{key}.{m}' for m in ['attn', 'norm1', 'ls1', 'drop_path1']]
    return selected_module, selected_module_attn


def compute_sparsity(paths):
    model = timm.create_model(args.model, pretrained=False).eval()
    n_head = model.blocks[0].attn.num_heads
    flops = FlopCountAnalysis(model, torch.randn(1, 3, 224, 224))
    flops.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    by_module = flops.by_module()
    non_block_flops = sum(by_module.get(n, 0) for n in NON_BLOCK_MODULES)

    fst, fst_total, pst = [], [], []
    for curr_path in paths.values():
        mods, mods_attn = selected_modules_vit(curr_path, n_head)
        selected = sum(by_module.get(n, 0) for n in mods) + sum(by_module.get(n, 0) for n in mods_attn) / n_head
        fst_total.append(selected / flops.total())
        fst.append((selected - non_block_flops) / by_module['blocks'])
        pst.append(sum(len(v) for v in curr_path.values()) / (len(curr_path) * (2 * n_head + 2)))
    return {"flops": {"path": {"block_only": float(np.mean(fst)), "with_classifier": float(np.mean(fst_total))}},
            "path_num": float(np.mean(pst))}


def compute_hit_rate(paths):
    torch.set_grad_enabled(False)
    dataset, num_classes = get_data(args)
    mt = get_model(args, num_classes)
    fwd_method_dict = return_forward_method_dict(args)

    org_decision, path_decision, evaluated, skipped = [], [], [], []
    for cnt, idx in enumerate(sorted(paths.keys())):
        images, labels = next(iter(DataLoader(Subset(dataset, [idx]), batch_size=1, shuffle=False)))
        images, labels = images.cuda(), labels.cuda()

        flow_tracer = CausalFlowTracer()
        flow_tracer, answer, curr_total_token_num, curr_total_block_num, _ = predict_from_normal_and_noise_input(
            images, flow_tracer, labels, mt, dataset, num_noise_sample=args.num_noise_sample)
        if not isinstance(answer, list):
            print("[Skip] sample {} is not correctly classified by the current model".format(idx), flush=True)
            skipped.append(idx)
            continue

        curr_meta_arg = {
            "total_block_num": curr_total_block_num, "total_token_num": curr_total_token_num, "mt": mt,
            "inp": {"pixel_values": images.repeat(args.num_noise_sample, 1, 1, 1)},
        }
        detailed = {b: {"corrupted": get_detailed_corrupted_flow_tracer_one_block(
            args=args, curr_meta_arg=curr_meta_arg, flow_tracer=flow_tracer, detailed_flow_tracer_idx=b)}
            for b in range(curr_total_block_num)}

        normal_pred = torch.max(flow_tracer.scores_normal, dim=0)[1]
        for bidx in range(curr_total_block_num):
            curr_block = block_initializer(args, mt.model.blocks[bidx])
            curr_block.forward = types.MethodType(fwd_method_dict['intervention_forward'], curr_block)
            curr_block.mlp.forward = types.MethodType(fwd_method_dict['custom_mlp_forward'], curr_block.mlp)
            curr_block.attn.forward = types.MethodType(fwd_method_dict["custom_attn_forward"], curr_block.attn)
            curr_block.cpt_trace_mode = True
            curr_block.cpt_cond = "path"
            curr_block.cpt_corrupted_feats = detailed[bidx]["corrupted"]
            curr_block.cpt_curr_subset = tuple(paths[idx][bidx])

        curr_pred, _, _ = predict_from_input(mt.model, curr_meta_arg["inp"], use_mean=True)
        for bidx in range(curr_total_block_num):
            block_initializer(args, mt.model.blocks[bidx])

        evaluated.append(idx)
        org_decision.append(normal_pred.item())
        path_decision.append(curr_pred.item())
        if (cnt + 1) % 50 == 0:
            print("Processing {:04d}/{:04d} | running hit rate {:.4f}".format(
                cnt + 1, len(paths), np.mean(np.asarray(org_decision) == np.asarray(path_decision))), flush=True)

    return float(np.mean(np.asarray(org_decision) == np.asarray(path_decision))), \
        {"org_decision": org_decision, "path_decision": path_decision, "index": evaluated, "skipped": skipped}


def main():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"

    save_path = args.save_path or os.path.join(args.result_folder, "path_forward_results")
    os.makedirs(save_path, exist_ok=True)

    paths = load_paths()
    print(len(paths), "samples")
    result = {"num_samples": len(paths), "sparsity": compute_sparsity(paths)}
    result["hit_rate"], decisions = compute_hit_rate(paths)
    result["num_skipped"] = len(decisions["skipped"])
    with open(os.path.join(save_path, SAVE_JSON_NAME.replace(".json", "_decisions.json")), "w") as f:
        json.dump(decisions, f)
    with open(os.path.join(save_path, SAVE_JSON_NAME), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"hit": result["hit_rate"], "FSt": result["sparsity"]["flops"]["path"]["block_only"],
                      "PSt": result["sparsity"]["path_num"]}, indent=2))


if __name__ == "__main__":
    main()
