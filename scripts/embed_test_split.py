"""Embed every test pair with one or more frozen-backbone checkpoints and report test Recall@K.

The DINOv3 backbone runs once per batch and every checkpoint's head reuses its features,
so evaluating several heads costs about the same as evaluating one.
"""
import argparse
from pathlib import Path
import sys

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import pandas as pd
import torch
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.seasonet import SeasoNetDataset
from src.models.model import SeasonAgnosticModel
from src.models.preprocessing import preprocess_images
from src.models.salad import SALADPool
from src.training.evaluation import retrieval_recall_at_k
from src.utils.device import get_device

HUB_DIR = Path.home() / ".cache/torch/hub/facebookresearch_dinov3_main"
PAIRS_PATH = REPO_DIR / "artifacts/pairs_clouds50_block10km_buffer2000m.parquet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, default=REPO_DIR / "artifacts/traverse")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def load_backbone(cfg) -> nn.Module:
    return torch.hub.load(
        str(HUB_DIR), cfg.model.backbone, source="local", weights=str(REPO_DIR / cfg.model.weights)
    )


def build_head(checkpoint: dict, backbone: nn.Module) -> nn.Module:
    cfg = OmegaConf.create(checkpoint["config"])
    state = checkpoint["model_state_dict"]
    if cfg.model.tuning != "frozen":
        raise ValueError("Only frozen-backbone checkpoints can share cached backbone features")

    if "dustbin_score" in state:
        salad = cfg.model.salad
        head = SALADPool(
            input_dim=backbone.embed_dim,
            num_clusters=salad.num_clusters,
            cluster_dim=salad.cluster_dim,
            token_dim=salad.token_dim,
            hidden_dim=salad.hidden_dim,
            dropout=salad.dropout,
            sinkhorn_iterations=salad.sinkhorn_iterations,
        )
        head.load_state_dict(state)
        return head

    model = SeasonAgnosticModel(
        backbone=backbone,
        embedding_dim=cfg.model.projection_head.embedding_dim,
        hidden_dim=cfg.model.projection_head.hidden_dim,
        projection_dropout=cfg.model.projection_head.dropout,
        season_classes=cfg.model.season_classifier.num_classes,
        projection_architecture=cfg.model.projection_head.architecture,
        patch_attention_config=cfg.model.patch_attention,
    )
    model.load_state_dict(state, strict=False)
    return HeadOnly(model)


class HeadOnly(nn.Module):
    def __init__(self, model: SeasonAgnosticModel):
        super().__init__()
        self.model = model

    def forward(self, cls_features: torch.Tensor, patch_features: torch.Tensor) -> torch.Tensor:
        patches = patch_features if self.model.patch_attention is not None else None
        return self.model.embed_features(cls_features, patches)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    checkpoints = {path: torch.load(path, map_location="cpu", weights_only=False) for path in args.checkpoints}
    configs = [OmegaConf.create(checkpoint["config"]) for checkpoint in checkpoints.values()]
    cfg = configs[0]
    if any(
        (other.model.backbone, other.model.image_size) != (cfg.model.backbone, cfg.model.image_size)
        for other in configs
    ):
        raise ValueError("All checkpoints must use the same backbone and image size")

    device = get_device()
    backbone = load_backbone(cfg).to(device).eval()
    heads = {path: build_head(checkpoint, backbone).to(device).eval() for path, checkpoint in checkpoints.items()}

    pairs = pd.read_parquet(PAIRS_PATH)
    dataset = SeasoNetDataset(pairs, split="test", data_dir=(REPO_DIR / cfg.data.data_dir).resolve())
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    mean, std = tuple(cfg.model.normalization.mean), tuple(cfg.model.normalization.std)

    def features(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        images = preprocess_images(images.to(device), cfg.model.image_size, mean, std)
        tokens = backbone.forward_features(images)
        return tokens["x_norm_clstoken"], tokens["x_norm_patchtokens"]

    embeddings = {path: {"summer": [], "snow": []} for path in heads}
    for batch in tqdm(loader, desc="Embedding test pairs"):
        for season, images in (("summer", batch.anchor), ("snow", batch.positive)):
            cls_features, patch_features = features(images)
            for path, head in heads.items():
                embeddings[path][season].append(head(cls_features, patch_features).float().cpu())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, seasons in embeddings.items():
        summer, snow = torch.cat(seasons["summer"]), torch.cat(seasons["snow"])
        metrics = {
            "summer_to_snow": retrieval_recall_at_k(summer, snow),
            "snow_to_summer": retrieval_recall_at_k(snow, summer),
        }
        mean_recall = {
            k: (metrics["summer_to_snow"][k] + metrics["snow_to_summer"][k]) / 2 for k in ("recall@1", "recall@5")
        }
        output = args.output_dir / f"embeddings_{path.stem}.pt"
        torch.save(
            {
                "checkpoint": str(path),
                "loc_id": dataset.pairs["loc_id"].tolist(),
                "summer": summer,
                "snow": snow,
                "metrics": metrics,
            },
            output,
        )
        print(
            f"{path.name}: mean R@1 {mean_recall['recall@1']:.4f}, mean R@5 {mean_recall['recall@5']:.4f} "
            f"-> {output.relative_to(REPO_DIR)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
