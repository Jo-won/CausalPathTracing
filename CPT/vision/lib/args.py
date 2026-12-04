import os
import argparse

MODEL_ALIASES = {
    "vit-tiny": "vit_tiny_patch16_224",
    "deit-tiny": "deit_tiny_patch16_224",
}


def resolve_model_name(name):
    return MODEL_ALIASES.get(name, name)


def add_data_args(parser):
    parser.add_argument('--gpu', default="0", type=str)
    parser.add_argument('--model', default="vit_tiny_patch16_224", type=str)
    parser.add_argument('--dataset', default="imagenet", choices=['imagenet', 'officehome'])
    parser.add_argument('--imagenet_root', default="data/ImageNet1k", type=str)
    parser.add_argument('--officehome_root', default="data/OfficeHome", type=str)
    parser.add_argument('--head_ckpt_dir', default="./checkpoints", type=str)
    parser.add_argument('--num_noise_sample', default=100, type=int)
    return parser


def arg_func():
    parser = argparse.ArgumentParser(description="Causal Path Tracing (CPT) for ViT / DeiT")
    add_data_args(parser)
    parser.add_argument('--save_root', default="jobs", type=str)
    parser.add_argument('--subset_search', default="minimality", choices=["minimality", "exhaustive"])
    parser.add_argument('--efficient_mode', action='store_true')
    parser.add_argument('--detailed_save', action='store_true')
    parser.add_argument('--slightly_quiet_mode', action='store_true')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--target_sample_index', default=None, type=str)
    parser.add_argument('--target_sample_index_list', default=None, type=str)
    args = parser.parse_args()
    args.model = resolve_model_name(args.model)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    return args
