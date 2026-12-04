import argparse

MODEL_ALIASES = {
    "gpt2-xs": "AlgorithmicResearchGroup/gpt2-xs",
    "pythia-14m": "EleutherAI/pythia-14m",
    "pythia-1b": "EleutherAI/pythia-1b",
}


def resolve_model_name(name):
    return MODEL_ALIASES.get(name, name)


def arg_func():
    parser = argparse.ArgumentParser(description="Causal Path Tracing (CPT) for language models")
    parser.add_argument('--gpu', default="0", type=str)
    parser.add_argument('--save_root', default="jobs", type=str)
    parser.add_argument('--model', default="pythia-14m", type=str)
    parser.add_argument('--dataset_type', default="rome_factual_1000", choices=['rome_factual_1000', 'lama_trex'])
    parser.add_argument('--num_noise_sample', default=100, type=int)
    parser.add_argument('--except_stopword', action='store_true')
    parser.add_argument('--subset_search', default="minimality", choices=["minimality", "exhaustive"])
    parser.add_argument('--efficient_mode', action='store_true')
    parser.add_argument('--slightly_quiet_mode', action='store_true')
    parser.add_argument('--detailed_save', action='store_true')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--target_sample_index', default=None, type=str)
    parser.add_argument('--target_sample_index_list', default=None, type=str)

    args = parser.parse_args()
    args.model = resolve_model_name(args.model)
    return args
