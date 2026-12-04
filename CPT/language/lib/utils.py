import os
import sys
import json
import time
import logging
import tarfile
from datetime import datetime
from functools import wraps
from pathlib import Path

import numpy as np
import torch
from nltk.corpus import stopwords

from lib.models import ModelAndTokenizer

DATA_DIR = "./data"
KNOWNS_URL = "https://rome.baulab.info/data/dsets/known_1000.json"


def set_utils(args):
    curr_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_name = args.model.split("/")[-1]
    save_root = os.path.join(args.save_root, "{}_{}".format(curr_time, model_name))
    if args.dataset_type != "rome_factual_1000":
        save_root += "_" + args.dataset_type
    if args.except_stopword:
        save_root += "_exStWd"
    if args.target_sample_index is not None:
        save_root += "_R{}".format(args.target_sample_index)
    args.save_root = save_root
    os.makedirs(args.save_root, exist_ok=True)

    # Logging
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    file_handler = logging.FileHandler(os.path.join(args.save_root, "log.txt"))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    func_time_saver = function_time_saver()
    if args.profile:
        current_dir = os.path.abspath(os.getcwd())
        imported_modules = {}
        for name, module in sys.modules.items():
            if module is None or getattr(module, '__file__', '') is None:
                continue
            if getattr(module, '__file__', '').startswith(current_dir):
                imported_modules[name] = module
        for module_name, module in imported_modules.items():
            for name, func in vars(module).items():
                if callable(func) and getattr(func, "__module__", None) == module_name \
                        and not getattr(func, '__is_decorated__', False) \
                        and func.__name__ != "measure_time_and_memory":
                    setattr(module, name, measure_time_and_memory(func_time_saver=func_time_saver)(func))

    with tarfile.open(os.path.join(args.save_root, 'sources.tar'), 'w') as tar:
        for f in os.listdir(os.getcwd()):
            if f.endswith(".py") and not os.path.isdir(f):
                tar.add(f)
        tar.add("lib")

    with open(os.path.join(args.save_root, 'args.txt'), 'w') as f:
        json.dump(dict(vars(args)), f, indent=2)

    args.save_result_root = os.path.join(args.save_root, "results")
    args.save_inpinfo_root = os.path.join(args.save_root, "inp_info")
    os.makedirs(args.save_result_root, exist_ok=True)
    os.makedirs(args.save_inpinfo_root, exist_ok=True)

    return logger, func_time_saver


def exclude_subsets(candidate, exclude_target):
    if len(exclude_target) == 0:
        return candidate
    new_candidate = []
    for cand in candidate:
        exclude_flag = False
        for ex in exclude_target:
            if len(set(ex).union(cand)) == len(cand):
                exclude_flag = True
                break
        if exclude_flag is False:
            new_candidate.append(cand)
    return new_candidate


def get_data(args):
    if args.dataset_type == "rome_factual_1000":
        return KnownsDataset(DATA_DIR)
    elif args.dataset_type == "lama_trex":
        return LamatrexDataset(DATA_DIR)
    raise ValueError(args.dataset_type)


def get_model(args):
    mt = ModelAndTokenizer(args.model, low_cpu_mem_usage=False, torch_dtype=None)
    if args.except_stopword:
        get_stopwords(args, mt)
    return mt


def get_stopwords(args, mt):
    stopword_ids = []
    for stopword in stopwords.words('english'):
        token_ids = mt.tokenizer.encode(' ' + stopword, add_special_tokens=False)
        if len(token_ids) == 1:
            stopword_ids.append(token_ids[0])
        token_ids = mt.tokenizer.encode(stopword, add_special_tokens=False)
        if len(token_ids) == 1:
            stopword_ids.append(token_ids[0])
    args.stwd_ids = sorted(list(set(stopword_ids)))


def decode_tokens(tokenizer, token_array):
    if hasattr(token_array, "shape") and len(token_array.shape) > 1:
        return [decode_tokens(tokenizer, row) for row in token_array]
    return [tokenizer.decode([t]) for t in token_array]


def make_inputs(tokenizer, prompts, device="cuda", pass_encoding=False):
    if pass_encoding is False:
        token_lists = [tokenizer.encode(p) for p in prompts]
    else:
        token_lists = prompts
    maxlen = max(len(t) for t in token_lists)
    if "[PAD]" in tokenizer.all_special_tokens:
        pad_id = tokenizer.all_special_ids[tokenizer.all_special_tokens.index("[PAD]")]
    else:
        pad_id = 0
    input_ids = [[pad_id] * (maxlen - len(t)) + t for t in token_lists]
    attention_mask = [[0] * (maxlen - len(t)) + [1] * len(t) for t in token_lists]
    return dict(
        input_ids=torch.tensor(input_ids).to(device),
        attention_mask=torch.tensor(attention_mask).to(device),
    )


def predict_from_input(model, inp, use_mean=False, stwd_mask=None):
    out = model(**inp)["logits"]
    if use_mean:
        probs = torch.softmax(out[:, -1], dim=1).mean(dim=0).unsqueeze(0)
    else:
        probs = torch.softmax(out[:, -1], dim=1)

    if stwd_mask is not None:
        desc_idx = torch.argsort(probs, dim=1, descending=True)
        sorted_stwd_mask = stwd_mask[desc_idx]
        preds = desc_idx[sorted_stwd_mask][0]
        p = probs[:, preds][0]
    else:
        p, preds = torch.max(probs, dim=1)
    return preds.unsqueeze(0), p.unsqueeze(0), out


def predict_from_normal_and_noise_input(
        prompt, flow_tracer, y, mt, num_noise_sample=100, correct_check_only=False):
    normal_inp = make_inputs(mt.tokenizer, [prompt] * num_noise_sample)

    answer_t = flow_tracer.trace_normal(mt.model, normal_inp)
    answer = decode_tokens(mt.tokenizer, answer_t)
    if correct_check_only:
        return y in answer[0]
    if y not in answer[0]:
        return -1, -1, -1, -1, -1

    noise_rand_seed = 0
    while True:
        corrupted_answer_t, _ = flow_tracer.trace_corrupted(
            mt.model, mt.tokenizer, prompt, rand_seed=noise_rand_seed, num_noise_sample=num_noise_sample)
        if answer_t.item() != corrupted_answer_t.item():
            break
        noise_rand_seed += 1
        logging.info("[Noise Finder] Changing the seed to find resampled tokens that change the output... "
                     "Current Seed:{}, Ans:{}".format(noise_rand_seed, answer[0]))

    curr_total_token_num = normal_inp["input_ids"].shape[-1]
    if hasattr(mt.model, "transformer"):
        curr_total_block_num = len(mt.model.transformer.h)
    elif hasattr(mt.model, "gpt_neox"):
        curr_total_block_num = len(mt.model.gpt_neox.layers)

    return flow_tracer, answer, curr_total_token_num, curr_total_block_num, normal_inp


class KnownsDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir: str):
        data_dir = Path(data_dir)
        known_loc = data_dir / "known_1000.json"
        if not known_loc.exists():
            print(f"{known_loc} does not exist. Downloading from {KNOWNS_URL}")
            data_dir.mkdir(exist_ok=True, parents=True)
            torch.hub.download_url_to_file(KNOWNS_URL, known_loc)
        with open(known_loc, "r") as f:
            self.data = json.load(f)
        print(f"Loaded dataset with {len(self)} elements")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]


class LamatrexDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir: str):
        known_loc = Path(data_dir) / "lama_trex.json"
        if not known_loc.exists():
            raise FileNotFoundError(known_loc)
        with open(known_loc, "r") as f:
            self.data = json.load(f)
        print(f"Loaded dataset with {len(self)} elements")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        return self.data[item]


class function_time_saver(object):
    def __init__(self):
        self.function_timer = {}

    def save(self, func_name, val_dict):
        if func_name not in self.function_timer:
            self.function_timer[func_name] = {
                "total_time": 0, "cpu_time": 0, "gpu_time": 0, "gpu_mem_u": 0, "gpu_mem_r": 0,
                "func_file_path": val_dict["func_file_path"]}
        for k in ["total_time", "cpu_time", "gpu_time", "gpu_mem_u", "gpu_mem_r"]:
            self.function_timer[func_name][k] += val_dict[k]

    def logging(self, logger, header=None):
        if len(self.function_timer) == 0:
            return
        keys = list(self.function_timer.keys())
        sorted_key = np.asarray(keys)[np.argsort([self.function_timer[k]["total_time"] for k in keys])]
        if header is not None:
            logger.info(header)
        for k in sorted_key:
            t = self.function_timer[k]
            logger.info("\t[Function Log] '{}' => Total time: {:.4f}s (CPU time: {:.4f}s, GPU time: {:.4f}s) | "
                        "GPU mem: (U) {:.2f}MB (R) {:.2f}MB\n\t\tFunction Path: '{}'".format(
                            k, t["total_time"], t["cpu_time"], t["gpu_time"], t["gpu_mem_u"], t["gpu_mem_r"],
                            t["func_file_path"]))
        logger.info("==============================\n\n")


def measure_time_and_memory(func_time_saver=None):
    def decorator(func):
        if getattr(func, '__is_decorated__', False):
            return func

        @wraps(func)
        def wrapper(*args, **kwargs):
            cpu_start_time = time.time()
            torch.cuda.synchronize()
            gpu_start = torch.cuda.Event(enable_timing=True)
            gpu_end = torch.cuda.Event(enable_timing=True)
            gpu_start.record()
            initial_memory = torch.cuda.memory_allocated()
            initial_reserved = torch.cuda.memory_reserved()

            result = func(*args, **kwargs)

            cpu_end_time = time.time()
            torch.cuda.synchronize()
            gpu_end.record()
            torch.cuda.synchronize()
            func_time_saver.save(func.__name__, {
                "total_time": time.time() - cpu_start_time,
                "cpu_time": cpu_end_time - cpu_start_time,
                "gpu_time": gpu_start.elapsed_time(gpu_end) / 1000.0,
                "gpu_mem_u": (torch.cuda.memory_allocated() - initial_memory) / (1024 * 1024),
                "gpu_mem_r": (torch.cuda.memory_reserved() - initial_reserved) / (1024 * 1024),
                "func_file_path": os.path.abspath(sys.modules[func.__module__].__file__),
            })
            return result

        wrapper.__is_decorated__ = True
        return wrapper
    return decorator
