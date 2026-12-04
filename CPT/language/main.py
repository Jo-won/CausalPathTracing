import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
from lib.args import arg_func
args = arg_func()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

import json
import random
import tqdm
import numpy as np
import torch

from lib.utils import set_utils, get_data, get_model, predict_from_normal_and_noise_input
from lib.causal_flow_tracer import CausalFlowTracer
from lib.search_func import top_down_causal_flow_trace


def set_seed(random_seed=0):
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


def in_target(li):
    if args.target_sample_index_list is not None:
        return li in args.target_sample_index_list
    if args.target_sample_index is not None:
        start, end = args.target_sample_index.split("_")
        if li < int(start):
            return False
        if end != "-" and li > int(end):
            return False
    return True


def save_paths(traced_paths, save_path):
    json_data = {str(k): [[int(i) for i in t] for t in v] for k, v in traced_paths.items()}
    with open(save_path, "w") as f:
        f.write("{\n")
        for idx, (k, paths) in enumerate(json_data.items()):
            f.write(f'  "{k}": [\n')
            for i, p in enumerate(paths):
                f.write(f"    {p}{',' if i < len(paths) - 1 else ''}\n")
            f.write("  ]" + ("," if idx < len(json_data) - 1 else "") + "\n")
        f.write("}\n")


def main():
    set_seed(0)
    logger, func_time_saver = set_utils(args)
    line_data = get_data(args)
    mt = get_model(args)
    func_time_saver.logging(logger, header="\n\n===============Prepare Function Log===============")

    if args.target_sample_index_list is not None:
        args.target_sample_index_list = [int(i) for i in args.target_sample_index_list.split(",")]

    logger.info("[Correct Check Start]")
    correct_ids = []
    for li, statement in tqdm.tqdm(enumerate(line_data), desc="Correct Check First"):
        flow_tracer = CausalFlowTracer(args)
        if predict_from_normal_and_noise_input(
                statement["prompt"], flow_tracer, statement["attribute"], mt,
                num_noise_sample=args.num_noise_sample, correct_check_only=True):
            correct_ids.append(li)
    logger.info("\t Correct Data Num.: {}".format(len(correct_ids)))
    np.savetxt(os.path.join(args.save_root, "correct_data_idx.txt"), np.asarray(correct_ids), fmt="%s")

    for li, statement in tqdm.tqdm(enumerate(line_data)):
        if not in_target(li):
            continue

        prompt = statement["prompt"]
        y = statement["attribute"]

        flow_tracer = CausalFlowTracer(args)
        flow_tracer, answer, curr_total_token_num, curr_total_block_num, _ = predict_from_normal_and_noise_input(
            prompt, flow_tracer, y, mt, num_noise_sample=args.num_noise_sample)

        logger.info("--------------------")
        if not isinstance(answer, list):
            logger.info("[Incorrect Answer Pass] Index:{}, Prompt:{}".format(li, prompt))
            continue

        logger.info("[Searching Start] Index:{}, Prompt:{}, Ans:{}".format(li, prompt, y))
        args.curr_save_dir = os.path.join(args.save_result_root, "R{:04d}".format(li))
        os.makedirs(args.curr_save_dir, exist_ok=True)

        curr_meta_arg = {
            "total_block_num": curr_total_block_num,
            "total_token_num": curr_total_token_num,
            "prompt": prompt,
            "mt": mt,
            "logger": logger,
        }
        stop_flag = top_down_causal_flow_trace(args=args, curr_meta_arg=curr_meta_arg, flow_tracer=flow_tracer)

        if stop_flag is False:
            np.savetxt(os.path.join(args.save_inpinfo_root, "I{:06d}.txt".format(li)),
                       ["li:{}\nprompt:{}\ny:{}".format(li, prompt, y)], fmt="%s")
            save_paths(flow_tracer.traced_paths, os.path.join(args.curr_save_dir, "C{:06d}.json".format(li)))

    func_time_saver.logging(logger, header="\n\n===============Function Log===============")


if __name__ == "__main__":
    main()
