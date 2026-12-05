"""Wave 3 visual encoder.

The public contract is ``VisualEncoder.encode(image_batch)``.  The encoder emits
local measurements only; it has no posterior, no duplicate canonicalization, and
no entity-existence decision.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from rhan_atlas.perception.heads import HeadOutputs, TypedHeads
from rhan_atlas.perception.ontology import ONTOLOGY_VERSION, validate_ontology_version
from rhan_atlas.perception.types import DetectionMeasurements, VisualMeasurements

PREPROCESS_VERSION = "preprocess-v1-518-rgb-imagenet"
ENCODER_VERSION = "wave3-visual-encoder-v1"
DINOV2_VITB14_VERSION = "dinov2-vitb14-lvd142m"
DINOV2_VITB14_SHA256 = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
DINOV2_VITB14_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth"


@dataclass(frozen=True)
class PreprocessConfig:
    size: int = 518
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    version: str = PREPROCESS_VERSION

    def __post_init__(self) -> None:
        if self.size < 14 or self.size % 14 != 0:
            raise ValueError("preprocessing size must be a positive multiple of 14")
        if len(self.mean) != 3 or len(self.std) != 3 or any(value <= 0 for value in self.std):
            raise ValueError("mean and std must each contain three positive-scale values")


@dataclass(frozen=True)
class BackboneOutput:
    layers: Mapping[int, torch.Tensor]
    grid_size: tuple[int, int]
    backbone_dim: int


def _to_rgb_chw(image: object) -> torch.Tensor:
    """Decode one RGB image without applying EXIF orientation.

    ``PIL.Image.convert('RGB')`` deliberately does not call ``exif_transpose``.
    Callers that require orientation correction must do it explicitly and record
    it in their preprocessing version.
    """

    if isinstance(image, torch.Tensor):
        tensor = image.detach().cpu()
        if tensor.ndim != 3 or tensor.shape[0] not in (3, 4):
            raise ValueError("image tensor must have shape (3|4, H, W)")
        if tensor.shape[0] == 4:
            tensor = tensor[:3]
        if tensor.dtype == torch.uint8:
            tensor = tensor.float() / 255.0
        else:
            tensor = tensor.float()
            if float(tensor.max()) > 1.0:
                tensor = tensor / 255.0
        return tensor.clamp(0.0, 1.0)

    if isinstance(image, str) or isinstance(image, Path):
        from PIL import Image

        with Image.open(image) as opened:
            return _to_rgb_chw(opened)

    if hasattr(image, "convert") and hasattr(image, "size"):
        import numpy as np

        array = np.asarray(image.convert("RGB"))
        return _to_rgb_chw(array)

    import numpy as np

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError("image array must have shape (H, W, 3|4)")
    if array.shape[2] == 4:
        array = array[:, :, :3]
    tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)
    if tensor.dtype == torch.uint8:
        tensor = tensor.float() / 255.0
    else:
        tensor = tensor.float()
        if float(tensor.max()) > 1.0:
            tensor = tensor / 255.0
    return tensor.clamp(0.0, 1.0)


def preprocess_image(image: object, config: PreprocessConfig = PreprocessConfig()) -> torch.Tensor:
    """Return a deterministic normalized ``(3, size, size)`` tensor."""

    tensor = _to_rgb_chw(image)
    resized = F.interpolate(
        tensor.unsqueeze(0),
        size=(config.size, config.size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).squeeze(0)
    mean = torch.tensor(config.mean, dtype=resized.dtype, device=resized.device).view(3, 1, 1)
    std = torch.tensor(config.std, dtype=resized.dtype, device=resized.device).view(3, 1, 1)
    return (resized - mean) / std


def preprocess_batch(
    image_batch: object, config: PreprocessConfig = PreprocessConfig()
) -> torch.Tensor:
    if isinstance(image_batch, torch.Tensor) and image_batch.ndim == 4:
        images: Sequence[object] = [image_batch[index] for index in range(image_batch.shape[0])]
    elif isinstance(image_batch, (list, tuple)):
        images = image_batch
    else:
        images = [image_batch]
    if not images:
        raise ValueError("image_batch must not be empty")
    return torch.stack([preprocess_image(image, config) for image in images], dim=0)


def _tokens_to_map(tokens: torch.Tensor, grid_size: tuple[int, int]) -> torch.Tensor:
    if tokens.ndim != 3:
        raise ValueError("backbone tokens must have shape (B, N, C)")
    grid_h, grid_w = grid_size
    batch, count, channels = tokens.shape
    if grid_h * grid_w != count:
        raise ValueError(
            f"token count {count} does not match grid {(grid_h, grid_w)}; "
            "the image must be a multiple of the patch stride"
        )
    return tokens.transpose(1, 2).reshape(batch, channels, grid_h, grid_w)


class FPN(nn.Module):
    """Three-level FPN with 1x1 laterals and 3x3 smoothing."""

    def __init__(self, backbone_dim: int = 768, hidden_dim: int = 256) -> None:
        super().__init__()
        if backbone_dim != 768 or hidden_dim != 256:
            raise ValueError("the accepted backbone/object widths are 768 and 256")
        self.lateral = nn.ModuleDict(
            {str(layer): nn.Conv2d(backbone_dim, hidden_dim, kernel_size=1) for layer in (6, 9, 12)}
        )
        self.smooth = nn.ModuleDict(
            {str(level): nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1) for level in (14, 28, 56)}
        )
        self.hidden_dim = hidden_dim

    def forward(
        self, layers: Mapping[int, torch.Tensor], grid_size: tuple[int, int]
    ) -> dict[int, torch.Tensor]:
        if set(layers) != {6, 9, 12}:
            raise ValueError("FPN requires backbone outputs from layers 6, 9, and 12")
        maps = {layer: _tokens_to_map(layers[layer], grid_size) for layer in (6, 9, 12)}
        p14 = self.smooth["14"](self.lateral["12"](maps[12]))
        l9 = self.lateral["9"](maps[9])
        p28 = self.smooth["28"](
            F.interpolate(l9, scale_factor=2.0, mode="bilinear", align_corners=False)
            + F.interpolate(p14, scale_factor=2.0, mode="bilinear", align_corners=False)
        )
        l6 = self.lateral["6"](maps[6])
        p56 = self.smooth["56"](
            F.interpolate(l6, scale_factor=4.0, mode="bilinear", align_corners=False)
            + F.interpolate(p28, scale_factor=2.0, mode="bilinear", align_corners=False)
        )
        return {14: p14, 28: p28, 56: p56}


class DeformableAttention2D(nn.Module):
    """Small multi-level deformable attention block.

    Sampling offsets and attention weights are predicted from each query.  The
    reference point is normalized to ``[0, 1]`` and converted to ``grid_sample``'s
    ``[-1, 1]`` convention internally.
    """

    def __init__(
        self,
        dim: int = 256,
        *,
        num_heads: int = 8,
        num_levels: int = 3,
        num_points: int = 4,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.value_proj = nn.ModuleList([nn.Conv2d(dim, dim, kernel_size=1) for _ in range(num_levels)])
        self.offset = nn.Linear(dim, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(dim, num_heads * num_levels * num_points)
        self.output_proj = nn.Linear(dim, dim)

    def forward(
        self,
        query: torch.Tensor,
        features: Sequence[torch.Tensor],
        reference_points: torch.Tensor,
    ) -> torch.Tensor:
        if len(features) != self.num_levels:
            raise ValueError(f"expected {self.num_levels} feature levels")
        batch, n_queries, channels = query.shape
        if channels != self.dim or reference_points.shape != (batch, n_queries, 2):
            raise ValueError("query or reference-point shape mismatch")
        offsets = torch.tanh(
            self.offset(query).view(
                batch, n_queries, self.num_heads, self.num_levels, self.num_points, 2
            )
        ) * 0.5
        weights = torch.softmax(
            self.attention_weights(query).view(
                batch, n_queries, self.num_heads, self.num_levels * self.num_points
            ),
            dim=-1,
        ).view(batch, n_queries, self.num_heads, self.num_levels, self.num_points)
        output_heads: list[torch.Tensor] = []
        for head in range(self.num_heads):
            head_parts: list[torch.Tensor] = []
            start = head * self.head_dim
            end = start + self.head_dim
            for level, feature in enumerate(features):
                value = self.value_proj[level](feature)[:, start:end]
                base = reference_points.unsqueeze(2)
                grid = base + offsets[:, :, head, level]
                grid = grid * 2.0 - 1.0
                sampled = F.grid_sample(
                    value,
                    grid,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=False,
                )
                sampled = sampled * weights[:, :, head, level].unsqueeze(1)
                head_parts.append(sampled.sum(dim=-1))
            # Each level contributes to the same head; sum levels, then concatenate
            # the independent head channels.
            output_heads.append(torch.stack(head_parts, dim=0).sum(dim=0))
        output = torch.cat(output_heads, dim=1).transpose(1, 2).contiguous()
        return self.output_proj(output)


class QueryDecoder(nn.Module):
    """64 object queries plus one scene query, attending to all FPN levels."""

    def __init__(
        self,
        *,
        dim: int = 256,
        num_queries: int = 64,
        num_heads: int = 8,
        num_levels: int = 3,
        num_points: int = 4,
    ) -> None:
        super().__init__()
        if dim != 256 or num_queries != 64:
            raise ValueError("the accepted decoder dimensions are 64 queries x 256")
        self.num_queries = num_queries
        self.object_queries = nn.Parameter(torch.randn(1, num_queries, dim) * 0.02)
        self.scene_query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.reference = nn.Linear(dim, 2)
        self.attention = DeformableAttention2D(
            dim,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=num_points,
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self, features: Mapping[int, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if set(features) != {14, 28, 56}:
            raise ValueError("decoder requires FPN levels 14, 28, and 56")
        batch = next(iter(features.values())).shape[0]
        queries = torch.cat(
            [
                self.object_queries.expand(batch, -1, -1),
                self.scene_query.expand(batch, -1, -1),
            ],
            dim=1,
        )
        references = torch.sigmoid(self.reference(queries))
        attended = self.attention(queries, [features[14], features[28], features[56]], references)
        attended = self.norm(attended + queries)
        return attended[:, : self.num_queries], attended[:, self.num_queries]


class DINOv2Backbone(nn.Module):
    """Adapter for the DINOv2 ViT-B/14 backbone without a substituted encoder."""

    def __init__(self, model: nn.Module, *, layer_indices: tuple[int, int, int] = (6, 9, 12)) -> None:
        super().__init__()
        self.model = model
        self.layer_indices = layer_indices
        self.backbone_dim = 768

    def forward(self, images: torch.Tensor) -> BackboneOutput:
        # DINOv2 block indices are zero-based; the public Wave 3 labels are 6/9/12.
        outputs = self.model.get_intermediate_layers(
            images,
            n=tuple(index - 1 for index in self.layer_indices),
            reshape=False,
            return_class_token=False,
        )
        if len(outputs) != 3:
            raise RuntimeError("DINOv2 did not return the three requested intermediate layers")
        count = outputs[0].shape[1]
        side = int(round(math.sqrt(count)))
        if side * side != count:
            raise RuntimeError("DINOv2 patch grid is not square")
        return BackboneOutput(
            layers={layer: output for layer, output in zip(self.layer_indices, outputs)},
            grid_size=(side, side),
            backbone_dim=self.backbone_dim,
        )


def verify_dinov2_checkpoint(path: str | Path) -> str:
    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"DINOv2 ViT-B/14 checkpoint not found at {checkpoint}; refusing to substitute"
        )
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != DINOV2_VITB14_SHA256:
        raise ValueError(
            f"DINOv2 checkpoint hash {digest} does not match the frozen "
            f"{DINOV2_VITB14_SHA256}"
        )
    return digest


def load_dinov2_vitb14(
    *,
    checkpoint_path: str | Path | None = None,
    repo_dir: str | Path | None = None,
    device: str = "cpu",
) -> DINOv2Backbone:
    """Load the verified local DINOv2 ViT-B/14 checkpoint.

    This function never downloads a different encoder.  If the pinned checkpoint
    is absent it fails closed with the expected path and digest.
    """

    checkpoint = checkpoint_path or os.environ.get("RHAN_DINOV2_CHECKPOINT")
    if checkpoint is None:
        checkpoint = Path.home() / ".cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    checkpoint = Path(checkpoint)
    verify_dinov2_checkpoint(checkpoint)
    repo = repo_dir or os.environ.get("RHAN_DINOV2_REPO")
    if repo is None:
        repo = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
    repo = Path(repo)
    if not (repo / "hubconf.py").is_file():
        raise FileNotFoundError(
            f"DINOv2 local hub repository not found at {repo}; refusing to download"
        )
    model = torch.hub.load(str(repo), "dinov2_vitb14", pretrained=False, source="local")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return DINOv2Backbone(model)


class VisualEncoder(nn.Module):
    """Stable visual measurement encoder."""

    def __init__(
        self,
        *,
        backbone: nn.Module,
        fpn: FPN | None = None,
        decoder: QueryDecoder | None = None,
        heads: TypedHeads,
        preprocess: PreprocessConfig = PreprocessConfig(),
        encoder_version: str = ENCODER_VERSION,
        checkpoint_id: str = DINOV2_VITB14_VERSION,
        ontology_version: str = ONTOLOGY_VERSION,
    ) -> None:
        super().__init__()
        validate_ontology_version(ontology_version)
        self.backbone = backbone
        self.fpn = fpn or FPN()
        self.decoder = decoder or QueryDecoder()
        self.heads = heads
        self.preprocess = preprocess
        self.encoder_version = encoder_version
        self.checkpoint_id = checkpoint_id
        self.ontology_version = ontology_version

    def _backbone_output(self, images: torch.Tensor) -> BackboneOutput:
        output = self.backbone(images)
        if isinstance(output, BackboneOutput):
            return output
        if isinstance(output, Mapping):
            count = next(iter(output.values())).shape[1]
            side = int(round(math.sqrt(count)))
            if side * side != count:
                raise ValueError("backbone patch grid is not square")
            return BackboneOutput(output, (side, side), 768)
        raise TypeError("backbone must return BackboneOutput or a layer mapping")

    def encode(self, image_batch: object) -> VisualMeasurements:
        images = preprocess_batch(image_batch, self.preprocess)
        mask_size = (math.ceil(images.shape[-2] / 4), math.ceil(images.shape[-1] / 4))
        if tuple(self.heads.mask_size) != mask_size:
            raise ValueError(
                f"head mask size {self.heads.mask_size} does not match preprocessed image {mask_size}"
            )
        with torch.no_grad():
            backbone_output = self._backbone_output(images)
            features = self.fpn(backbone_output.layers, backbone_output.grid_size)
            query_tokens, scene_token = self.decoder(features)
            heads: HeadOutputs = self.heads(query_tokens)
        batch_size, n_queries, _ = query_tokens.shape
        if n_queries != 64:
            raise RuntimeError("the encoder must produce exactly 64 object queries")
        detections: list[DetectionMeasurements] = []
        for batch_index in range(batch_size):
            for query_index in range(n_queries):
                detections.append(
                    DetectionMeasurements(
                        batch_index=batch_index,
                        query_index=query_index,
                        objectness_logit=heads.objectness_logits[batch_index, query_index],
                        objectness_probability=heads.objectness_probabilities[batch_index, query_index],
                        box_mean=heads.box_mean[batch_index, query_index],
                        box_log_variance=heads.box_log_variance[batch_index, query_index],
                        mask_logits=heads.mask_logits[batch_index, query_index],
                        category_logits=heads.category_logits[batch_index, query_index],
                        color_logits=heads.color_logits[batch_index, query_index],
                        visibility_logits=heads.visibility_logits[batch_index, query_index],
                        geometry_log_variance=heads.geometry_log_variance[batch_index, query_index],
                        object_token=heads.object_tokens[batch_index, query_index],
                    )
                )
        return VisualMeasurements(
            detections=tuple(detections),
            scene_token=scene_token,
            preprocess_version=self.preprocess.version,
            encoder_version=self.encoder_version,
            checkpoint_id=self.checkpoint_id,
            ontology_version=self.ontology_version,
            image_size=(images.shape[-2], images.shape[-1]),
            grid_size=backbone_output.grid_size,
            batch_size=batch_size,
        )
