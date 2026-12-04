import os
import copy
import json
import types
import itertools

import numpy as np
import torch
import tqdm

from lib.utils import exclude_subsets, predict_from_input
from lib.causal_flow_tracer import CausalFlowTracer, return_forward_method_dict


def block_initializer(args, curr_block):
    forward_method_dict = return_forward_method_dict(args)
    curr_block.forward = types.MethodType(forward_method_dict["org_block_forward"], curr_block)
    curr_block.mlp.forward = types.MethodType(forward_method_dict["org_mlp_forward"], curr_block.mlp)
    curr_block.attn.forward = types.MethodType(forward_method_dict["org_attn_forward"], curr_block.attn)
    for module in [curr_block, curr_block.mlp, curr_block.attn]:
        for k in [k for k in module.__dict__.keys() if k.startswith("cpt_")]:
            delattr(module, k)
    return curr_block


def set_intervention_forward(curr_block, fwd_method_dict):
    curr_block.forward = types.MethodType(fwd_method_dict["intervention_forward"], curr_block)
    curr_block.mlp.forward = types.MethodType(fwd_method_dict["custom_mlp_forward"], curr_block.mlp)
    curr_block.attn.forward = types.MethodType(fwd_method_dict["custom_attn_forward"], curr_block.attn)


def get_detailed_corrupted_flow_tracer_one_block(args, curr_meta_arg, flow_tracer, detailed_flow_tracer_idx):
    fwd_method_dict = return_forward_method_dict(args)
    detailed_flow_tracer = CausalFlowTracer()
    detailed_flow_tracer.init_node()

    for bidx in range(curr_meta_arg["total_block_num"]):
        curr_block = block_initializer(args, curr_meta_arg["mt"].model.blocks[bidx])
        if bidx == detailed_flow_tracer_idx - 1:
            curr_block.forward = types.MethodType(fwd_method_dict["pass_corrupted_block_forward"], curr_block)
            curr_block.cpt_feats_corrupted = flow_tracer.feats_corrupted[bidx]
            curr_block.cpt_feats_k_corrupted = flow_tracer.feats_k_corrupted[bidx]
            curr_block.cpt_feats_v_corrupted = flow_tracer.feats_v_corrupted[bidx]
        elif bidx == detailed_flow_tracer_idx:
            if bidx == 0:
                curr_block.cpt_feats_corrupted_init = flow_tracer.feats_corrupted_init
            set_intervention_forward(curr_block, fwd_method_dict)
            curr_block.cpt_flow_tracer = detailed_flow_tracer
            curr_block.cpt_save_mode = True
        else:
            curr_block.forward = types.MethodType(fwd_method_dict["pass_block_forward"], curr_block)
            curr_block.cpt_feats_normal = flow_tracer.feats_normal[bidx]
            curr_block.cpt_feats_k_normal = flow_tracer.feats_k_normal[bidx]
            curr_block.cpt_feats_v_normal = flow_tracer.feats_v_normal[bidx]

    with torch.no_grad():
        predict_from_input(curr_meta_arg["mt"].model, curr_meta_arg["inp"])

    for bidx in range(curr_meta_arg["total_block_num"]):
        block_initializer(args, curr_meta_arg["mt"].model.blocks[bidx])
    return detailed_flow_tracer


def cause_edge_classifier(args, curr_meta_arg, flow_tracer):
    cond_bool, preds, ps = [], [], []
    for cond in ["counterfactual", "contingency"]:
        if args.efficient_mode and cond == "counterfactual":
            cond_bool.append(True)
            preds.append(copy.deepcopy(curr_meta_arg["normal_pred"]))
            ps.append(copy.deepcopy(curr_meta_arg["normal_p"]))
            continue

        fwd_method_dict = return_forward_method_dict(args)
        for bidx in range(curr_meta_arg["total_block_num"]):
            curr_block = block_initializer(args, curr_meta_arg["mt"].model.blocks[bidx])
            if bidx < curr_meta_arg["curr_block_idx"]:
                curr_block.forward = types.MethodType(fwd_method_dict["pass_block_forward"], curr_block)
                curr_block.cpt_feats_normal = flow_tracer.feats_normal[bidx]
                curr_block.cpt_feats_k_normal = flow_tracer.feats_k_normal[bidx]
                curr_block.cpt_feats_v_normal = flow_tracer.feats_v_normal[bidx]
            elif bidx == curr_meta_arg["curr_block_idx"]:
                set_intervention_forward(curr_block, fwd_method_dict)
                curr_block.cpt_trace_mode = True
                curr_block.cpt_cond = cond
                curr_block.cpt_corrupted_feats = curr_meta_arg["detailed_flow_tracer"][bidx]["corrupted"]
                curr_block.cpt_curr_subset = curr_meta_arg["curr_subset"]
            else:
                set_intervention_forward(curr_block, fwd_method_dict)
                curr_block.cpt_trace_mode = True
                curr_block.cpt_cond = "path"
                curr_block.cpt_corrupted_feats = curr_meta_arg["detailed_flow_tracer"][bidx]["corrupted"]
                curr_block.cpt_curr_subset = tuple(set().union(*flow_tracer.traced_paths[bidx]))

        with torch.no_grad():
            curr_pred, curr_p, _ = predict_from_input(curr_meta_arg["mt"].model, curr_meta_arg["inp"], use_mean=True)
        preds.append(copy.deepcopy(curr_pred))
        ps.append(copy.deepcopy(curr_p))

        changed = (torch.unique(curr_pred) != curr_meta_arg["normal_pred"]).any().item()
        cond_bool.append(changed if cond == "counterfactual" else not changed)

    cond_bool = torch.tensor(cond_bool)
    actual_cause_bool = (cond_bool == True).all().item()

    if (not args.slightly_quiet_mode) or actual_cause_bool:
        curr_meta_arg["logger"].info("\t\t ({})[Subset: {}] | org:{}({}) path:CF-{}({}), CT-{}({})".format(
            "Causal" if actual_cause_bool else "Non-causal",
            curr_meta_arg["curr_subset"],
            curr_meta_arg["normal_pred"].item(), round(curr_meta_arg["normal_p"].item(), 5),
            preds[0].item() if args.efficient_mode is False else "",
            round(ps[0].item(), 5) if args.efficient_mode is False else "PASS",
            preds[1].item(), round(ps[1].item(), 5)))

    decision_save = {
        "CF": [str(preds[0].item()), str(ps[0].item())] if args.efficient_mode is False else ["None", "None"],
        "CT": [str(preds[1].item()), str(ps[1].item())],
    }
    return actual_cause_bool, cond_bool, decision_save


def minimality_search(args, curr_meta_arg, flow_tracer):
    curr_meta_arg["logger"].info("[MinSearch Start]")

    detailed_flow_tracer = {}
    for idx in range(curr_meta_arg["curr_block_idx"], curr_meta_arg["total_block_num"]):
        detailed_flow_tracer[idx] = {"corrupted": get_detailed_corrupted_flow_tracer_one_block(
            args=args, curr_meta_arg=curr_meta_arg, flow_tracer=flow_tracer, detailed_flow_tracer_idx=idx)}
    curr_meta_arg["detailed_flow_tracer"] = detailed_flow_tracer

    normal_p, normal_pred = torch.max(flow_tracer.scores_normal, dim=0)
    curr_meta_arg["normal_p"] = normal_p
    curr_meta_arg["normal_pred"] = normal_pred

    n_head = curr_meta_arg['mt'].model.blocks[0].attn.num_heads
    curr_meta_arg["num_path_node"] = n_head * 2 + 2
    Xs_index = np.arange(curr_meta_arg["num_path_node"])

    selected_subset = []
    minsear_iter = list(range(1, curr_meta_arg["num_path_node"] + 1))
    for curr_step in minsear_iter:
        curr_step_subset = list(itertools.combinations(Xs_index, curr_step))
        if args.subset_search == "minimality":
            subset_candidate = exclude_subsets(curr_step_subset, selected_subset)
        else:
            subset_candidate = copy.deepcopy(curr_step_subset)

        if len(subset_candidate) != 0:
            curr_meta_arg["logger"].info("\t MinSearch Step: ({}/{}) -> Target Num.: {}".format(
                curr_step, max(minsear_iter), len(subset_candidate)))

        save_decision, save_subset = {}, {}
        curr_meta_arg["curr_step"] = curr_step
        for curr_subset in subset_candidate:
            curr_meta_arg["curr_subset"] = curr_subset
            actual_cause_bool, _, decision_save = cause_edge_classifier(
                args=args, curr_meta_arg=curr_meta_arg, flow_tracer=flow_tracer)
            if actual_cause_bool:
                selected_subset.append(curr_subset)
                if args.detailed_save:
                    save_decision[len(save_subset)] = decision_save
                    save_subset[len(save_subset)] = list(map(str, curr_subset))

        if args.detailed_save:
            detailed_block_dir = os.path.join(args.curr_save_dir, "detailed",
                                              "block_{:02d}".format(curr_meta_arg["curr_block_idx"]))
            os.makedirs(detailed_block_dir, exist_ok=True)
            with open(os.path.join(detailed_block_dir, "step_{:03d}.json".format(curr_step)), "w") as f:
                json.dump({
                    "org_decision": [curr_meta_arg["normal_pred"].item(), curr_meta_arg["normal_p"].item()],
                    "subset_decision": save_decision,
                    "subset": save_subset,
                }, f, indent=4)

    stop_flag = False
    if len(selected_subset) == 0:
        curr_meta_arg["logger"].info("[Error] Selected subsets are empty!")
        with open(os.path.join(args.save_root, "log_error_samples.txt"), "a") as f:
            f.write("sample {} has empty selected subset error.\n".format(args.curr_sample_idx))
        stop_flag = True

    for bidx in range(curr_meta_arg["total_block_num"]):
        block_initializer(args, curr_meta_arg["mt"].model.blocks[bidx])
    return selected_subset, stop_flag


def top_down_causal_flow_trace(args, curr_meta_arg, flow_tracer):
    curr_meta_arg["inp"] = {"pixel_values": curr_meta_arg["images"].repeat(args.num_noise_sample, 1, 1, 1)}
    stop_flag = False
    for curr_block_idx in tqdm.tqdm(range(curr_meta_arg["total_block_num"] - 1, -1, -1)):
        curr_meta_arg["curr_block_idx"] = curr_block_idx
        curr_meta_arg["logger"].info("-----------Block Change----------- Block:{}".format(curr_block_idx))
        selected_subset, stop_flag = minimality_search(args=args, curr_meta_arg=curr_meta_arg, flow_tracer=flow_tracer)
        if stop_flag:
            curr_meta_arg["logger"].info("Stopping early at block {} due to empty selected subset".format(curr_block_idx))
            break
        flow_tracer.traced_paths[curr_block_idx] = copy.deepcopy(selected_subset)
    return stop_flag
