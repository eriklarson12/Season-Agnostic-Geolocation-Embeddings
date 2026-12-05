# SAGE: Season-Agnostic Geolocation Embeddings for UAV Localization

Wynnson Zheng, Erik Larson. CS 4644/7643 Deep Learning, Georgia Tech, Fall 2026.

**[Read the final report (PDF)](docs/SAGE_final_report.pdf)**

![Simulated drone flight over held-out test tiles in Bavaria](docs/flight_route.png)

*A simulated 52 km drone flight over held-out test tiles in Bavaria. Left: the summer query images along the route. Middle: frozen DINOv3 places 0 of 37 queries within 1 km. Right: our 49-region attention pooling residuals place all 37 on the correct tile.*

## Summary

GPS jamming and spoofing make drones that can localize without GPS more important. One approach is visual place recognition (VPR). The drone matches its camera image against a database of satellite tiles. This breaks when the seasons differ. A drone flying in winter has trouble matching a summer map.

We learn embeddings that stay the same across seasons. We train on [SeasoNet](https://zenodo.org/records/6979994), Sentinel-2 tiles over Germany in summer and snow. The backbone is a frozen DINOv3 ViT-S/16. We train with a contrastive (InfoNCE) loss that pulls summer and winter images of the same place together.

Our method, **attention pooling residuals**, pools DINOv3 patch tokens into regional descriptors. It adds them to the CLS token through a learned residual: `z = L2Norm(CLS + γ · z_regional)`. The backbone stays frozen, so features can be cached and training takes minutes on a MacBook.

### Results

Mean Recall@1/@5 over both directions (summer to winter and winter to summer) on our geographic test split of 14,458 locations. The split shares no pixels with training.

| Method | Backbone | Recall@1 (%) | Recall@5 (%) |
|---|---|---|---|
| No training | DINOv3 ViT-S/16, frozen | 6.8 | 11.9 |
| MLP projection head | DINOv3, frozen | 75.6 | 90.2 |
| SALAD (16 bins + dustbin) | DINOv3, frozen | 98.2 | 99.5 |
| LoRA (layers 11, 12) | DINOv3 w/ LoRA | 98.7 | 99.6 |
| **Attention pooling residuals (49 regions)** | DINOv3, frozen | **98.8** | **99.7** |

Takeaways:

- The CLS token is the bottleneck. An MLP head on it plateaus around 75%, even with more hard negatives and larger batches.
- Local structure survives snow. Field edges, roads, rivers and forest boundaries stay put while color and texture change.
- More regions helped more than an MLP. 49 regions reach 98.8%, while 4 regions with an MLP reach 94.2%.

Limitations: queries are satellite tiles aligned with the database, not real drone images. We only test summer and snow in Germany, and each configuration was trained once with one seed. See the report for the full ablations, saliency maps and failure analysis.

## Repository layout

```
docs/                   Final report PDF and README figure
notebooks/              Jupyter notebooks, numbered in the order they should be run
src/preprocessing/      Reusable data cleaning, normalization, and spatial helpers
src/models/             Model loading and image-to-embedding helpers
src/training/           Retrieval metrics and model-agnostic evaluation
scripts/                Training and evaluation entry points
config/                 Training, evaluation, and preprocessing configuration
artifacts/              Generated preprocessing outputs (git-ignored)
pyproject.toml          Python dependencies
data                    Symlink to your local SeasoNet copy (git-ignored)
```

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## PACE GPU

From the local repository root, set `REMOTE` to the PACE login host and destination directory. Create the destination directory first if needed.

```bash
REMOTE='username@login-host:/path/to/Season-Agnostic-Geolocation-Embeddings/'
ssh username@login-host 'mkdir -p /path/to/Season-Agnostic-Geolocation-Embeddings'
```

Sync the code, excluding local data and generated artifacts:

```bash
rsync -avh --progress \
  --exclude '.git/' \
  --exclude '.venv/' \
  --exclude '__pycache__/' \
  --exclude '.env' \
  --exclude 'data/' \
  --exclude 'artifacts/' \
  ./ \
  "$REMOTE"
```

After changing the Slurm job script or training configuration, sync only the changed files:

```bash
rsync -avh scripts/train_patch_attention.sbatch \
  "$REMOTE"scripts/

rsync -avh config/train_config.yaml \
  "$REMOTE"config/
```

Sync the filtered train/validation data bundle:

```bash
rsync -avh --progress \
  artifacts/cluster_bundle/ \
  "$REMOTE"
```

Sync any cached weights. `--partial --inplace` retains partial progress when the transfer is interrupted and works with the older `rsync` shipped by macOS:

```bash
rsync -avh --progress --partial --inplace \
  artifacts/patch_features_dinov3_vits16_pairs_clouds50_block10km_buffer2000m.pt \  # replace with your cache path
  "$REMOTE"artifacts/
```

Sync the DINOv3 weights:

```bash
rsync -avh --progress \
  artifacts/weights/ \
  "$REMOTE"artifacts/weights/
```

On PACE, run this on an allocated GPU node:

```bash
module load uv/0.9.17
module load cuda/12.9.1
uv sync --locked --no-default-groups --group nvidia
uv run --no-sync python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name())"
```

LoRA patch-attention training needs cached tokens entering the first LoRA block. Create them once after syncing the train/validation data, weights, and configuration:

```bash
sbatch scripts/extract_lora_tokens.sbatch
```

After the extraction job finishes, submit the LoRA patch-attention training job:

```bash
sbatch scripts/train_patch_attention.sbatch
squeue -u "$USER"
```

Train the frozen SALAD baseline from the same cached CLS and patch features:

```bash
sbatch scripts/train_salad_cached.sbatch
```

Train the frozen four-region patch-attention ablation with the current projection head:

```bash
sbatch scripts/train_frozen_regional_patch_attention.sbatch
```

Train the cached LoRA baseline without patch attention after token extraction completes:

```bash
sbatch scripts/train_lora.sbatch
```

Follow the running job's training output and errors, replacing `<job-id>` with the ID returned by `sbatch`:

```bash
tail -f slurm-patch-attn-<job-id>.out
tail -f slurm-patch-attn-<job-id>.err
```

## Scripts

Train attention pooling without a final projection head. This keeps the learnable patch-attention pooling fusion and directly L2-normalizes its 384-D output:

```bash
uv run python scripts/train_cached.py \
  model.tuning=frozen \
  model.patch_attention.enabled=true \
  model.projection_head.architecture=identity \
  training.sampled_hard_negatives_per_anchor=0 \
  checkpoint.run_name=dinov3_vits16_patch_attention_identity
```

Create geographic split, hard-negative, and manifest artifacts:

```bash
uv run python scripts/preprocess.py
```

Evaluate the configured model on the geographic test split:

```bash
uv run python scripts/evaluate.py
```

Set `evaluation.mode: "frozen"` in `config/evaluation_config.yaml` to evaluate frozen model instead.

### DINOv3

DINOv3 weights are gated. Accept the license on the [model page](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) or through the [DINOv3 repo](https://github.com/facebookresearch/dinov3), download `dinov3_vits16_pretrain_lvd1689m-08c60483.pth`, and put it in `artifacts/weights/`. Then select it with config overrides (or the same keys in the config files):

```bash
uv run python scripts/evaluate.py evaluation.mode=frozen \
  model.repository=facebookresearch/dinov3 model.backbone=dinov3_vits16 \
  model.weights=artifacts/weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
```

`scripts/extract_features.py` and `scripts/train_cached.py` take the same overrides.

Train the model:

```bash
uv run python scripts/train.py
```

Resume interrupted raw-image training from its last checkpoint:

```bash
uv run python scripts/train.py --resume artifacts/checkpoints/<run_name>_last.pt
```

Train heads on cached frozen-DINOv2 features:

```bash
uv run python scripts/train_cached.py
```

Resume interrupted cached-feature training from its last checkpoint:

```bash
uv run python scripts/train_cached.py --resume artifacts/checkpoints/<run_name>_last.pt
```

Train LoRA on cached DINOv3 tokens. The cache holds the tokens entering the first block in `model.lora.target_modules` (~17 GB for block 10), so only the LoRA blocks and heads run during training. `model.tuning=frozen` uses the same cache for a matched frozen baseline, and `model.patch_attention.enabled` works with either:

```bash
uv run python scripts/extract_tokens.py
uv run python scripts/train_cached_lora.py model.tuning=lora
```

Plot last-block CLS self-attention for trained checkpoints on one location, with the summer/snow attention-map correlation (example output in `figures/`):

```bash
uv run python scripts/plot_cls_attention.py <loc_id> figures/<name>.png \
  --run "Frozen=artifacts/checkpoints/<frozen>_best.pt" --run "LoRA=artifacts/checkpoints/<lora>_best.pt"
```

Use the same model architecture and scheduler configuration when resuming. To extend a completed cosine-scheduled run, start a new fine-tuning phase with an explicitly chosen scheduler rather than resuming its final checkpoint.

Checkpoints are saved as `<run_name>_best.pt` and `<run_name>_last.pt` under `artifacts/checkpoints`. Set `checkpoint.run_name` in `config/train_config.yaml` for each independent run. View training metrics with:

```bash
uv run tensorboard --logdir artifacts/tensorboard
```

### Test-split evaluation and flight visualization

Embed every test pair with one or more frozen-backbone checkpoints (attention pooling, projection heads, or SALAD) and print mean Recall@1/@5 over both directions. DINOv3 runs once per batch and every head reuses its features. The script loads DINOv3 from the local torch hub cache, so run `torch.hub.load("facebookresearch/dinov3", ...)` once first if `~/.cache/torch/hub/facebookresearch_dinov3_main` is missing. It takes about 10 minutes on an M-series MacBook:

```bash
uv run python scripts/embed_test_split.py \
  artifacts/checkpoints/dinov3_vits16_frozen_regional49_patch_attention_identity_NO_MLP_hard0_b256_best.pt \
  artifacts/checkpoints/dinov3_vits16_salad_k16_d16_t128_hard0_b256_best.pt
```

Each checkpoint writes `artifacts/traverse/embeddings_<checkpoint>.pt`. Plot a simulated drone flight through the largest connected region of test tiles. Summer tiles along the route are the queries, the whole winter test set is the database, and the frozen DINOv3 CLS cache from `scripts/extract_features.py` is the baseline. The map is a mosaic of the SeasoNet tiles themselves, so no map service is needed:

```bash
uv run python scripts/plot_traverse.py \
  artifacts/traverse/embeddings_dinov3_vits16_frozen_regional49_patch_attention_identity_NO_MLP_hard0_b256_best.pt \
  --gif
```

This writes to `figures/traverse/`: `traverse_route` (summer route vs. each model's top-1 winter match), `traverse_similarity` (AnyLoc-style similarity of one query to every winter tile on the route), and `traverse_flight.gif` (an animated version for slides). Use `--waypoints` to change the route length, `--query-step` to pick the query in the similarity plot, and `--label` to rename the trained model. The outputs are git-ignored because they are large.

## Data

We use the [SeasoNet](https://zenodo.org/records/6979994) dataset (Sentinel-2 tiles over Germany). Download these files from Zenodo:

| File | Size |
|---|---|
| `meta.csv` | 0.25 GB |
| `splits.zip` | 0.01 GB |
| `snow.zip` | 14.1 GB |
| `summer.zip` | 62.5 GB |

Unzipped, the data takes about 87 GB and about 5.8 million files. Keep it outside the repo and link it in. A symlink is instant, while copying 5.8 million files into the repo is very slow:

```bash
ln -s /path/to/seasonet data
```
