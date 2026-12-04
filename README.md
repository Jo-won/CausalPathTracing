# Decision Path Tracing for Causal Analysis in Transformers

Official code for Causal Path Tracing (CPT), NeurIPS 2026.

[Paper](https://neurips.cc/virtual/2026/poster/153801)

![CPT overview](assets/overview.png)

## Environment

- Ubuntu 20.04, CUDA 11.8, PyTorch 2.1.0

```
conda env create -f environment.yml
conda activate cpt
python -c "import nltk; nltk.download('stopwords')"
```

## Fast run

`CPT/paper_results/traced_causal_paths/{language,vision}/<dataset>_<model>/results` contains the CPT paths of the samples evaluated in the paper. To evaluate all of them, set `GPU`, `IMAGENET_ROOT` and `OFFICEHOME_ROOT` at the top of `eval_paper_results.sh` and run:

```
bash eval_paper_results.sh
```

For the dataset formats, see [Vision](#vision). Language datasets are included in `CPT/language/data`, and models are downloaded from Hugging Face.

Results are saved in `path_forward_results` of each folder. A single setting can be evaluated with, e.g.

```
cd CPT/language
bash scripts/evaluate.sh ../paper_results/traced_causal_paths/language/rome_factual_1000_pythia-14m pythia-14m rome_factual_1000 0
```

## Directory

- `CPT/language`: CPT for GPT2-xs, Pythia-14m and Pythia-1b (Knowns1000, T-REx)
- `CPT/vision`: CPT for ViT-T and DeiT-T (ImageNet, OfficeHome)
- `CPT/paper_results`: traced causal paths used in the paper

Main algorithm: `CPT/*/main.py` and `CPT/*/lib/search_func.py`

## Path nodes

The traced path of a sample is saved as `results/RXXXX/CXXXXXX.json` (`{block index: [causal node sets]}`).
Node indices of each block:

- 0: residual
- 1: MLP(residual)
- 2 ~ H+1: attention head h
- H+2 ~ 2H+1: MLP(attention head h) (not in Pythia, which uses parallel residual)

## Language

```
cd CPT/language
bash scripts/trace.sh pythia-14m rome_factual_1000 0
bash scripts/evaluate.sh jobs/<trace_folder> pythia-14m rome_factual_1000 0
bash scripts/evaluate_minimal.sh jobs/<trace_folder> pythia-14m rome_factual_1000 0
python calculate_empirical_p.py jobs/<trace_folder>
```

- model: `gpt2-xs`, `pythia-14m`, `pythia-1b`
- dataset: `rome_factual_1000`, `lama_trex`
- `evaluate.sh` saves `J_union_path.json` (decision preservation) and `J_min_block_wise_off_path.json` (decision flipping) in `<trace_folder>/path_forward_results`. `evaluate_minimal.sh` saves results of further sparsification in `path_forward_results_minimal`.

## Vision

```
cd CPT/vision
bash scripts/trace.sh vit-tiny imagenet 0
bash scripts/evaluate.sh jobs/<trace_folder> vit-tiny imagenet 0
```

- Set dataset paths with `--imagenet_root` and `--officehome_root` (default: `data/ImageNet1k` and `data/OfficeHome` under `CPT/vision`).
  - ImageNet: torchvision ImageNet format (`meta.bin` and `val/<wnid>/*.JPEG`)
  - OfficeHome: `Art`, `Clipart`, `Product`, `RealWorld` folders
- For OfficeHome, the classifier heads in `checkpoints/` are used on top of the ImageNet-pretrained backbone.

## Related repositories

- NT (node tracing): https://github.com/kmeng01/rome
- ET (edge tracing): https://github.com/Aaquib111/edge-attribution-patching
- ET-IG (edge tracing with integrated gradients): https://github.com/hannamw/EAP-IG
- Self-repair analysis: https://github.com/starship006/backup_research

## Citation

```
@inproceedings{jo2026decision,
  title={Decision Path Tracing for Causal Analysis in Transformers},
  author={Jo, Won and Kwon, Dahee and Baek, Jongeun and Kang, Cheongwoong and Choi, Jaesik},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

## Use of AI

AI (Claude) was used only to organize this repository for release: cleaning up the code structure, writing the run scripts and environment file, and writing this README. The method, algorithms and experiments were designed and implemented by the authors.
