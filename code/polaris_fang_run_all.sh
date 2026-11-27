# Polaris ADME-Fang 6-task — run script for the 5 models (STL/MTL configuration of the original paper)
# Server: VPN_Node02 | conda: admet-mtl | repo: /nas/tk_ahn/ADMET-MTL/qadmet
# Training mode per model:  D-MPNN=MTL, MoLFormer=MTL, CheMeleon=STL, GraphMVP=STL, MAP=STL
# All recipe schemas validated OK. Weight files (chemeleon_mp.pt, graphmvp_hybrid.pth) confirmed.

cd /nas/tk_ahn/ADMET-MTL/qadmet
conda activate admet-mtl
PY=python

# =====================================================================
# Group A — no feature precompute needed (graph backbone = synthetic featurize)
# =====================================================================

# A1. D-MPNN  MTL   (from-scratch, grouped head, Kendall UW)
$PY -m qadmet.cli.main train --recipe recipes/train/mtl_dmpnn_robust_polaris_fang.yaml --devices 1

# A2. CheMeleon  STL  (AdapterGNN paper r=128, bottleneck head)   [chemeleon_mp.pt ✓]
$PY -m qadmet.cli.main train --recipe recipes/train/stl_chemeleon_paper_polaris_fang.yaml --devices 1

# A3. GraphMVP  STL  (AdapterGNN paper r=64, bottleneck head)     [graphmvp_hybrid.pth ✓]
$PY -m qadmet.cli.main train --recipe recipes/train/stl_graphmvp_paper_polaris_fang.yaml --devices 1

# =====================================================================
# Group B — requires the molformer_tokens parquet first (MoLFormer / MAP)
# =====================================================================

# B0. (Once) Precompute MoLFormer tokens for the Polaris SMILES
$PY -m qadmet.cli.main precompute --recipe recipes/precompute/polaris_fang_molformer_tokens.yaml

# B0b. Symlink the output parquet to the path referenced by the dataset yaml
HASH_DIR=$(ls -d artifacts/precompute/precompute_polaris_fang_molformer_tokens/*/ | head -1)
ln -sf "${HASH_DIR}data/molformer_tokens.parquet" data/embeddings/polaris_fang_molformer_tokens.parquet
ls -la data/embeddings/polaris_fang_molformer_tokens.parquet

# B1. MoLFormer  MTL  (LoRA r=16, grouped head)                  [MoLFormer-XL 84M base]
$PY -m qadmet.cli.main train --recipe recipes/train/mtl_molformer_robust_polaris_fang.yaml --devices 1

# B2. MAP  STL  (joint 3-modality: CheMeleon+MoLFormer+GraphMVP, robust_attention, bottleneck head)
#     ※ joint-fusion STL does not support DDP → sequential on a single GPU (6 tasks × 5 seeds = 30 models)
$PY -m qadmet.cli.main train --recipe recipes/train/stl_map_robust_polaris_fang.yaml --devices 1

# =====================================================================
# Option — DDP (2-GPU): applies only to MTL backbones (dmpnn / molformer). STL uses a single GPU.
# =====================================================================
# torchrun --nproc_per_node=2 -m qadmet.cli.main train \
#   --recipe recipes/train/mtl_molformer_robust_polaris_fang.yaml --devices 2 --strategy ddp

# =====================================================================
# Option — smoke test (1 seed, 2 epochs)
# =====================================================================
# $PY -m qadmet.cli.main train --recipe recipes/train/mtl_dmpnn_robust_polaris_fang.yaml \
#   -o trainer.max_epochs=2 -o trainer.seeds='[0]' --force
