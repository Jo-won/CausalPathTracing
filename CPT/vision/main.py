import os
import random

from lib.args import arg_func

args = arg_func()

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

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


def target_indices(args, n):
    if args.target_sample_index_list is not None:
        s = args.target_sample_index_list
        if os.path.isfile(s):
            s = open(s).read()
        return [int(i) for i in s.replace("\n", ",").split(",") if i.strip() != ""]
    if args.target_sample_index is not None:
        start, end = map(int, args.target_sample_index.split("_"))
        return list(range(start, min(end, n)))
    return list(range(n))


def save_paths(path, traced_paths):
    json_data = {str(k): [[int(i) for i in t] for t in v] for k, v in traced_paths.items()}
    with open(path, "w") as f:
        f.write("{\n")
        for idx, (k, paths) in enumerate(json_data.items()):
            f.write(f'  "{k}": [\n')
            for i, p in enumerate(paths):
                f.write(f"    {p}{',' if i < len(paths) - 1 else ''}\n")
            f.write("  ]" + ("," if idx < len(json_data) - 1 else "") + "\n")
        f.write("}\n")


def main():
    logger, func_time_saver = set_utils(args)
    dataset, num_classes = get_data(args)
    mt = get_model(args, num_classes)
    func_time_saver.logging(logger, header="\n\n===============Prepare Function Log===============")

    for sample_idx in target_indices(args, len(dataset)):
        set_seed(0)
        images, labels = next(iter(DataLoader(Subset(dataset, [sample_idx]), batch_size=1, shuffle=False)))
        images, labels = images.cuda(), labels.cuda()
        args.curr_sample_idx = sample_idx

        flow_tracer = CausalFlowTracer()
        flow_tracer, answer, curr_total_token_num, curr_total_block_num, _ = predict_from_normal_and_noise_input(
            images, flow_tracer, labels, mt, dataset, num_noise_sample=args.num_noise_sample)

        logger.info("--------------------")
        if not isinstance(answer, list):
            logger.info("[Incorrect Answer Pass] Index:{}, Label:{}".format(sample_idx, labels[0].item()))
            continue
        logger.info("[Searching Start] Index:{}, Label:{}, Pred:{}".format(sample_idx, labels[0].item(), answer))

        args.curr_save_dir = os.path.join(args.save_result_root, "R{:04d}".format(sample_idx))
        os.makedirs(args.curr_save_dir, exist_ok=True)

        curr_meta_arg = {
            "total_block_num": curr_total_block_num,
            "total_token_num": curr_total_token_num,
            "images": images,
            "mt": mt,
            "logger": logger,
        }
        stop_flag = top_down_causal_flow_trace(args=args, curr_meta_arg=curr_meta_arg, flow_tracer=flow_tracer)

        if stop_flag is False:
            np.savetxt(os.path.join(args.save_inpinfo_root, "I{:06d}.txt".format(sample_idx)),
                       ["idx:{}\nlabel:{}\npred:{}".format(sample_idx, labels[0].item(), answer[0])], fmt="%s")
            save_paths(os.path.join(args.curr_save_dir, "C{:06d}.json".format(sample_idx)), flow_tracer.traced_paths)
        func_time_saver.logging(logger, header="\n\n===============Sample {} Function Log===============".format(sample_idx))


if __name__ == "__main__":
    main()
