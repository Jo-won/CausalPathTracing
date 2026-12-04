import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import argparse
from itertools import combinations
from collections import defaultdict

from lib.args import resolve_model_name

parser = argparse.ArgumentParser()
parser.add_argument('--gpu', default="0", type=str)
parser.add_argument('--result_folder', required=True, type=str)
parser.add_argument('--path_agg_type', default="union", choices=['union', 'min_block_wise'])
parser.add_argument('--interv_target', default="off_path", choices=['off_path', 'on_path'])
parser.add_argument('--num_noise_sample', default=100, type=int)
parser.add_argument('--model', default="pythia-14m", type=str)
parser.add_argument('--dataset_type', default="rome_factual_1000", choices=['rome_factual_1000', 'lama_trex'])
parser.add_argument('--except_stopword', action='store_true')
parser.add_argument('--path_fwd_rst_path', default=None, type=str)
parser.add_argument('--path_fwd_idx_root', default=None, type=str)
parser.add_argument('--minimal_post_tracing', action='store_true')
args = parser.parse_args()
args.model = resolve_model_name(args.model)
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

SAVE_JSON_NAME = "J_{}_{}.json".format(args.path_agg_type, "path" if args.interv_target == "off_path" else "off_path")

import copy
import json
import types
import random
import tqdm
import numpy as np
import torch
from fvcore.nn import FlopCountAnalysis

from lib.utils import get_data, get_model, make_inputs, predict_from_input, predict_from_normal_and_noise_input
from lib.search_func import block_initializer, get_detailed_corrupted_flow_tracer_one_block
from lib.causal_flow_tracer import CausalFlowTracer, return_forward_method_dict
from lib.for_sparsity import selected_module_gptxs, selected_module_pythia


def get_blocks(model):
    if hasattr(model, "transformer"):
        return model.transformer.h
    return model.gpt_neox.layers


def select_modules(result, n_head, only_block=False):
    if "pythia" in args.model:
        return selected_module_pythia(result, n_head, only_block=only_block)
    elif "gpt2" in args.model:
        return selected_module_gptxs(result, n_head, only_block=only_block)
    raise NotImplementedError(args.model)


def sum_flops(flops, module_names):
    by_module = flops.by_module()
    return sum(by_module[name] for name in module_names if name in by_module)


def cal_flops(result, n_head, flops, only_block=False):
    selected_module, selected_module_attn = select_modules(result, n_head, only_block=only_block)
    return sum_flops(flops, selected_module) + sum_flops(flops, selected_module_attn) / n_head


def interv_forward(flow_tracer, curr_meta_arg, curr_path_result_zip):
    fwd_method_dict = return_forward_method_dict(args)
    for bidx, curr_block in enumerate(get_blocks(curr_meta_arg["mt"].model)):
        curr_block = block_initializer(args, curr_block)
        curr_block.forward = types.MethodType(fwd_method_dict['intervention_forward'], curr_block)
        curr_block.mlp.forward = types.MethodType(fwd_method_dict['custom_mlp_forward'], curr_block.mlp)
        if hasattr(curr_block, "attn"):
            curr_block.attn.forward = types.MethodType(fwd_method_dict["custom_attn_forward"], curr_block.attn)
        elif hasattr(curr_block, "attention"):
            curr_block.attention.forward = types.MethodType(fwd_method_dict["custom_attn_forward"], curr_block.attention)

        curr_block.cpt_trace_mode = True
        curr_block.cpt_cond = "path"
        curr_block.cpt_corrupted_feats = curr_meta_arg["detailed_flow_tracer"][bidx]["corrupted"]
        if args.interv_target == "off_path":
            curr_block.cpt_curr_subset = tuple(curr_path_result_zip[bidx])
        else:
            curr_block.cpt_curr_subset = tuple(np.setdiff1d(
                np.arange(curr_meta_arg["num_path_node"]), curr_path_result_zip[bidx]).tolist())

    with torch.no_grad():
        curr_pred, curr_p, raw_out = predict_from_input(
            curr_meta_arg["mt"].model, curr_meta_arg["inp"], use_mean=True, stwd_mask=flow_tracer.stwd_mask)
        raw_out_sftmx = torch.softmax(raw_out[:, -1], dim=1).mean(dim=0).unsqueeze(0)
        desc_idx = torch.argsort(raw_out_sftmx, dim=1, descending=True)
        if args.except_stopword is False:
            output = torch.index_select(raw_out_sftmx, 1, desc_idx.squeeze(0)).squeeze(0)
            pred_order = desc_idx.squeeze(0)
        else:
            preds = desc_idx[flow_tracer.stwd_mask[desc_idx]]
            output = torch.index_select(raw_out_sftmx, 1, preds).squeeze(0)
            pred_order = preds

    for curr_block in get_blocks(curr_meta_arg["mt"].model):
        block_initializer(args, curr_block)

    token_id_to_index = {token.item(): i for i, token in enumerate(pred_order)}
    sorted_pred_order = torch.tensor([token_id_to_index[i.item()] for i in curr_meta_arg["normal_pred_order"]])
    return curr_pred, output[sorted_pred_order]


def find_min_union(curr_block_raw_result, curr_path_decision, curr_causal_path_result_zip,
                   block_idx, flow_tracer, curr_meta_arg, n_head, flops):
    sets = [frozenset(s) for s in curr_block_raw_result]
    lens = [len(s) for s in sets]
    n = len(sets)
    seen = set()
    for k in range(1, n + 1):
        by_sum = defaultdict(list)
        for c in combinations(range(n), k):
            by_sum[sum(lens[i] for i in c)].append(c)
        for s in sorted(by_sum):
            unions = []
            for c in by_sum[s]:
                u = frozenset().union(*(sets[i] for i in c))
                if u not in seen:
                    seen.add(u)
                    unions.append((c, u, cal_flops({block_idx: list(u)}, n_head, flops, only_block=True)))
            unions.sort(key=lambda x: (len(x[1]), x[2]))
            for c, u, _ in tqdm.tqdm(unions, desc="Total Set #: {}, Comb num:{}, |union|:{}".format(n, k, s)):
                curr_causal_path_result_zip[block_idx] = list(u)
                min_path_decision, min_path_output = interv_forward(flow_tracer, curr_meta_arg, curr_causal_path_result_zip)
                if curr_path_decision.item() == min_path_decision.item():
                    return c, list(u), min_path_decision, min_path_output
    return None, None, None, None


def write_path_json(path_zip, save_path):
    json_data = {str(k): [[int(i) for i in v]] for k, v in path_zip.items()}
    with open(save_path, "w") as f:
        f.write("{\n")
        for idx, (k, paths) in enumerate(json_data.items()):
            f.write(f'  "{k}": [\n')
            for i, p in enumerate(paths):
                f.write(f"    {p}{',' if i < len(paths) - 1 else ''}\n")
            f.write("  ]" + ("," if idx < len(json_data) - 1 else "") + "\n")
        f.write("}\n")


def load_paths():
    common_ridxs = None
    if args.path_fwd_idx_root is not None:
        with open(args.path_fwd_idx_root) as f:
            common_ridxs = [int(x) for x in f.read().strip().split(",")]

    causal_path_result_zip, raw_path_result_zip = {}, {}
    results_path = os.path.join(args.result_folder, "results")
    for curr_result in sorted(os.listdir(results_path)):
        idx = int(curr_result.split("R")[-1])
        if common_ridxs is not None and idx not in common_ridxs:
            continue
        with open(os.path.join(results_path, curr_result, "C{:06d}.json".format(idx))) as f:
            path_data = json.load(f)
        raw_path_result_zip[idx] = path_data

        curr_result_zip = {int(b): list(set.union(*[set(p) for p in paths])) for b, paths in path_data.items()}
        if args.path_agg_type == "min_block_wise":
            min_len, min_idx = 10e+7, -1
            for b, nodes in curr_result_zip.items():
                if len(nodes) < min_len:
                    min_len, min_idx = len(nodes), b
            curr_result_zip = {b: (v if b == min_idx else []) for b, v in curr_result_zip.items()}
        causal_path_result_zip[idx] = curr_result_zip
    return causal_path_result_zip, raw_path_result_zip


def main():
    random_seed = 0
    torch.set_grad_enabled(False)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)
    os.environ['PYTHONHASHSEED'] = str(random_seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"

    if args.path_fwd_rst_path is None:
        args.path_fwd_rst_path = os.path.join(args.result_folder, "path_forward_results")
    os.makedirs(args.path_fwd_rst_path, exist_ok=True)

    causal_path_result_zip, raw_path_result_zip = load_paths()
    line_data = get_data(args)
    mt = get_model(args)

    inputs = mt.tokenizer("Hello, this is a test input.", return_tensors="pt")
    if "pythia" in args.model:
        n_head = mt.model.config.num_attention_heads
        total_block_path_term = n_head + 2

        class WrappedModel(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, input_ids):
                return self.model(input_ids=input_ids, use_cache=False).logits

        with torch.no_grad():
            flops = FlopCountAnalysis(WrappedModel(mt.model), (inputs["input_ids"].cuda(),)).unsupported_ops_warnings(False)
        classifier_name, blocks_name, final_ln_name = 'model.embed_out', 'model.gpt_neox', 'model.gpt_neox.final_layer_norm'
    elif "gpt2" in args.model:
        n_head = mt.model.config.n_head
        total_block_path_term = 2 * n_head + 2
        with torch.no_grad():
            flops = FlopCountAnalysis(mt.model, (inputs["input_ids"].cuda(),)).unsupported_ops_warnings(False)
        classifier_name, blocks_name, final_ln_name = 'lm_head', 'transformer', 'transformer.ln_f'
    else:
        raise NotImplementedError(args.model)

    total_flops = flops.total()
    by_module = flops.by_module()
    flops_list, flops_list_wo_classifier, flops_list_block = [], [], []
    num_path_terms, num_path_terms_block = [], []
    for curr_result in causal_path_result_zip.values():
        curr_block_path_term = [len(i) for i in curr_result.values()]
        num_path_terms.append(sum(curr_block_path_term) / (len(curr_result) * total_block_path_term))
        selected_flops = cal_flops(curr_result, n_head, flops)
        flops_list.append(selected_flops / total_flops)
        flops_list_wo_classifier.append((selected_flops - by_module[classifier_name]) / by_module[blocks_name])
        if args.path_agg_type == "min_block_wise":
            total_flops_one_block = (by_module[blocks_name] - by_module[final_ln_name]) / len(curr_result)
            flops_list_block.append(cal_flops(curr_result, n_head, flops, only_block=True) / total_flops_one_block)
            num_path_terms_block.append(sum(curr_block_path_term) / total_block_path_term)

    sparsity_result = {
        "flops": {
            "org": {
                "in_blocks": (by_module[blocks_name] / total_flops * 100, by_module[blocks_name]),
                "in_classifier": (by_module[classifier_name] / total_flops * 100, by_module[classifier_name]),
            },
            "path": {"block_only": np.mean(flops_list_wo_classifier), "with_classifier": np.mean(flops_list)},
        },
        "path_num": np.mean(num_path_terms),
    }
    if args.path_agg_type == "min_block_wise":
        sparsity_result["one_block"] = {"flops": np.mean(flops_list_block), "path_num": np.mean(num_path_terms_block)}

    if args.minimal_post_tracing:
        flops_list_minimal, num_path_terms_minimal = [], []
        minimal_path_path = os.path.join(args.path_fwd_rst_path, "minimal_path")
        os.makedirs(minimal_path_path, exist_ok=True)

    sample_wise_result = {"org_decision": [], "path_decision": [], "org_output": [], "path_output": []}
    cnt = 0
    prgs = tqdm.tqdm(enumerate(line_data))
    for li, statement in prgs:
        if li not in causal_path_result_zip:
            continue

        prompt = statement["prompt"]
        flow_tracer = CausalFlowTracer(args)
        flow_tracer, answer, _, curr_total_block_num, _ = predict_from_normal_and_noise_input(
            prompt, flow_tracer, statement["attribute"], mt, num_noise_sample=args.num_noise_sample)

        curr_meta_arg = {"total_block_num": curr_total_block_num, "prompt": prompt, "mt": mt,
                         "inp": make_inputs(mt.tokenizer, [prompt] * args.num_noise_sample)}
        curr_meta_arg["detailed_flow_tracer"] = {
            b: {"corrupted": get_detailed_corrupted_flow_tracer_one_block(
                args=args, curr_meta_arg=curr_meta_arg, flow_tracer=flow_tracer, detailed_flow_tracer_idx=b)}
            for b in range(curr_total_block_num)}

        desc_idx = torch.argsort(flow_tracer.scores_normal, dim=0, descending=True)
        if args.except_stopword is False:
            normal_pred = desc_idx[0]
            pred_ord = desc_idx
        else:
            pred_ord = desc_idx[flow_tracer.stwd_mask[desc_idx]]
            normal_pred = pred_ord[0]
        curr_meta_arg["normal_pred"] = normal_pred
        curr_meta_arg["normal_output"] = torch.index_select(flow_tracer.scores_normal, 0, pred_ord)
        curr_meta_arg["normal_pred_order"] = pred_ord
        curr_meta_arg["num_path_node"] = total_block_path_term

        curr_causal_path_result_zip = copy.deepcopy(causal_path_result_zip[li])
        curr_path_decision, curr_path_output = interv_forward(flow_tracer, curr_meta_arg, curr_causal_path_result_zip)

        if args.minimal_post_tracing:
            curr_json_path = os.path.join(minimal_path_path, "C{:06d}.json".format(li))
            for block_idx in sorted(map(int, raw_path_result_zip[li].keys())):
                found_c, found_u, _, _ = find_min_union(
                    raw_path_result_zip[li][str(block_idx)], curr_path_decision,
                    copy.deepcopy(curr_causal_path_result_zip), block_idx, flow_tracer, curr_meta_arg, n_head, flops)
                if found_c is not None:
                    curr_causal_path_result_zip[block_idx] = found_u

            minimal_flops = cal_flops(curr_causal_path_result_zip, n_head, flops) - by_module[classifier_name]
            flops_list_minimal.append(minimal_flops / by_module[blocks_name])
            curr_b_p_num = [len(i) for i in curr_causal_path_result_zip.values()]
            num_path_terms_minimal.append(sum(curr_b_p_num) / (len(curr_causal_path_result_zip) * total_block_path_term))
            curr_path_decision, curr_path_output = interv_forward(flow_tracer, curr_meta_arg, curr_causal_path_result_zip)
            write_path_json(curr_causal_path_result_zip, curr_json_path)

        sample_wise_result["org_decision"].append(curr_meta_arg["normal_pred"].item())
        sample_wise_result["path_decision"].append(curr_path_decision.item())
        sample_wise_result["org_output"].append(curr_meta_arg["normal_output"].cpu())
        sample_wise_result["path_output"].append(curr_path_output.cpu())
        cnt += 1
        prgs.set_description("Processing line {:4d}/{:4d}".format(cnt, len(causal_path_result_zip)))

    org_decision = torch.tensor(sample_wise_result["org_decision"])
    path_decision = torch.tensor(sample_wise_result["path_decision"])
    org_output = torch.vstack(sample_wise_result["org_output"])
    path_output = torch.vstack(sample_wise_result["path_output"])

    metric = {"hit_rate": (org_decision == path_decision).float().mean().item()}
    metric["top1_faithful"] = (path_output[:, 0] / org_output[:, 0]).mean().item()
    metric["top1_decision_improv"] = (path_output[:, 0] - org_output[:, 0]).mean().item()
    org_top2 = org_output[:, 0] - org_output[:, 1]
    path_top2 = path_output[:, 0] - path_output[:, 1]
    metric["top2_faithful"] = (path_top2 / org_top2).mean().item()
    metric["top2_decision_improv"] = (path_top2 - org_top2).mean().item()
    org_all = torch.vstack([org_output[:, 0] - org_output[:, i] for i in range(1, org_output.shape[1])])
    path_all = torch.vstack([path_output[:, 0] - path_output[:, i] for i in range(1, path_output.shape[1])])
    metric["all_faithful"] = (path_all.mean(0) / org_all.mean(0)).mean().item()
    metric["all_decision_improv"] = (path_all.mean(0) - org_all.mean(0)).mean().item()

    if args.minimal_post_tracing:
        sparsity_result["minimal"] = {"flops": np.mean(flops_list_minimal), "path_num": np.mean(num_path_terms_minimal)}
    metric["sparsity"] = sparsity_result

    with open(os.path.join(args.path_fwd_rst_path, SAVE_JSON_NAME), "w") as f:
        json.dump(metric, f, indent=4)
    print(json.dumps({"hit_rate": metric["hit_rate"],
                      "FSt": sparsity_result["flops"]["path"]["block_only"],
                      "PSt": sparsity_result["path_num"]}, indent=2))


if __name__ == "__main__":
    main()
