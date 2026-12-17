"""Standalone SPLA L2 untargeted attack.

This file contains its own configuration, model loading, SMT attack,
projection, ablation, and output handling. Copying this file alone is
sufficient; no config.py, spla package, or sibling script is imported.
Install the third-party requirements, then replace the external paths
marked with "......" below, or provide command-line overrides.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import z3
import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
import re
import time
from PIL import Image, ImageOps

# Configuration for this standalone script.
NORM: Literal["Linf", "L2", "L0"] = "L2"
TARGETED = False
INPUT_DIRECTORY = r"......"
OUTPUT_DIRECTORY = r"......"
WEIGHT_PATH = r"......"
CLASS_INDEX_PATH = r"......"

MODEL_NAME = "resnet18"
NUM_CLASSES = 1000
IMAGE_SIZE = (224, 224)
DEVICE = "auto"
MAX_IMAGES = None

# These are example settings, not reconstructed settings from published tables.
# Linf and L2 budgets use 8-bit image units. L0 counts changed channel values.
BUDGET = 8.0 * math.sqrt(3 * IMAGE_SIZE[0] * IMAGE_SIZE[1])
MAX_STEPS = 256
MASK_PERCENTILE = 90.0
SOLVER_TIMEOUT_MS = 10000
ENABLE_ABLATION = True
MAX_ABLATION_STEPS = 32

# The targeted scripts keep this requested target fixed for each input image.
# Images already predicted as TARGET_CLASS are excluded from attack statistics.
TARGET_CLASS = 0


Norm = Literal["Linf", "L2", "L0"]


@dataclass(frozen=True)
class AttackConfig:
    norm: Norm = NORM
    budget: float = BUDGET
    max_steps: int = 256
    mask_percentile: float = 90.0
    solver_timeout_ms: int = 10000
    ablation: bool = True
    max_ablation_steps: int = 32

    def __post_init__(self) -> None:
        if self.norm not in ("Linf", "L2", "L0"):
            raise ValueError("norm must be Linf, L2, or L0")
        if not math.isfinite(self.budget) or self.budget < 0:
            raise ValueError("budget must be finite and nonnegative")
        if self.norm == "L0" and not float(self.budget).is_integer():
            raise ValueError("The L0 budget must be an integer channel-value count")
        if self.max_steps < 1 or self.solver_timeout_ms < 1:
            raise ValueError("max_steps and solver_timeout_ms must be positive")
        if not 0 <= self.mask_percentile < 100:
            raise ValueError("mask_percentile must be in [0, 100)")
        if self.max_ablation_steps < 1:
            raise ValueError("max_ablation_steps must be positive")


@dataclass
class AttackResult:
    adversarial: np.ndarray
    original_label: int
    adversarial_label: int
    target_label: int | None
    success: bool
    status: str
    iterations: int
    restored_values: int
    changed_before_ablation: int
    changed_values: int
    linf: float
    l2: float
    model_forward_calls: int


def top_k_mask(scores: np.ndarray, count: int) -> np.ndarray:
    """Select exactly count elements, resolving ties by flat index."""
    flat = np.asarray(scores, dtype=np.float64).ravel()
    if not np.all(np.isfinite(flat)):
        raise ValueError("Selection scores must be finite")
    count = min(max(int(count), 0), flat.size)
    selected = np.zeros(flat.size, dtype=bool)
    if count:
        indices = np.argsort(-flat, kind="stable")[:count]
        selected[indices] = True
    return selected.reshape(scores.shape)


def solve_smt_step(
    margin_gradient: np.ndarray,
    mask: np.ndarray,
    timeout_ms: int = 10000,
) -> tuple[np.ndarray, str]:
    """Ask Z3 for integer one-level changes that increase a local margin.

    Zero gradients remain unchanged. They are not added as impossible strict
    inequalities to the joint solver. Unknown/timeout is reported as failure;
    the function never substitutes a different attack for the SMT solver.
    """
    gradient = np.asarray(margin_gradient, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if gradient.shape != mask.shape:
        raise ValueError("Gradient and mask shapes must match")
    if not np.all(np.isfinite(gradient)):
        raise ValueError("The margin gradient contains non-finite values")
    updates = np.zeros(gradient.shape, dtype=np.int16)
    indices = np.flatnonzero(mask.ravel() & (gradient.ravel() != 0))
    if not indices.size:
        return updates, "no_nonzero_gradient"

    solver = z3.Solver()
    solver.set(timeout=int(timeout_ms))
    variables: list[tuple[int, z3.ArithRef]] = []
    for flat_index in indices:
        index = int(flat_index)
        variable = z3.Int(f"delta_{index}")
        coefficient = z3.RealVal(repr(float(gradient.ravel()[index])))
        solver.add(z3.Or(variable == -1, variable == 0, variable == 1))
        solver.add(variable * coefficient > 0)
        variables.append((index, variable))

    outcome = solver.check()
    if outcome == z3.unsat:
        return updates, "solver_unsat"
    if outcome != z3.sat:
        return updates, "solver_unknown: " + solver.reason_unknown()
    assignment = solver.model()
    for index, variable in variables:
        updates.ravel()[index] = assignment.eval(variable).as_long()
    return updates, "sat"


def project_image(
    candidate: np.ndarray,
    original: np.ndarray,
    norm: Norm,
    budget: float,
    support: np.ndarray,
) -> np.ndarray:
    """Return a quantized feasible image relative to the immutable original.

    Linf uses a coordinate-wise clip. L2 uses radial projection followed by
    rounding perturbations toward zero, which preserves feasibility on the
    integer image grid. L0 uses a fixed support selected before iteration.
    """
    reference = np.asarray(original, dtype=np.int16)
    candidate = np.clip(np.asarray(candidate, dtype=np.float64), 0, 255)
    delta = candidate - reference
    delta[~support] = 0
    if norm == "Linf":
        limit = math.floor(budget)
        delta = np.clip(delta, -limit, limit)
    elif norm == "L2":
        length = float(np.linalg.norm(delta.ravel()))
        if length > budget:
            delta *= budget / length
    elif norm == "L0":
        if int(np.count_nonzero(support)) > int(budget):
            raise ValueError("The fixed L0 support exceeds the requested budget")
    else:
        raise ValueError("Unsupported norm")
    delta = np.trunc(delta).astype(np.int16)
    return np.clip(reference + delta, 0, 255).astype(np.int16)


def perturbation_metrics(original: np.ndarray, adversarial: np.ndarray) -> dict[str, float | int]:
    delta = adversarial.astype(np.float64) - original.astype(np.float64)
    return {
        "changed_values": int(np.count_nonzero(delta)),
        "linf": float(np.max(np.abs(delta))),
        "l2": float(np.linalg.norm(delta.ravel())),
    }


class SPLA:
    """Generate one targeted or untargeted adversarial RGB image at a time.

    The default mask and ablation retain the pasted code's input-gradient
    approach. This implementation does not silently replace them with Grad-CAM
    or frequency-amplitude ranking. Model normalization is applied internally.
    """

    def __init__(
        self,
        model: nn.Module,
        config: AttackConfig,
        device: str | torch.device | None = None,
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
    ) -> None:
        if device is None:
            parameter = next(model.parameters(), None)
            device = parameter.device if parameter is not None else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.config = config
        if len(mean) != 3 or len(std) != 3 or any(s <= 0 for s in std):
            raise ValueError("RGB normalization requires three positive standard deviations")
        self.mean = torch.tensor(mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.forward_calls = 0

    def _tensor(self, chw_image: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(chw_image.astype(np.float32) / 255.0, device=self.device).unsqueeze(0)

    def _logits(self, image: torch.Tensor) -> torch.Tensor:
        self.forward_calls += 1
        logits = self.model((image - self.mean) / self.std)
        if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or logits.shape[0] != 1:
            raise ValueError("The model must return a [1, classes] logits tensor")
        if logits.shape[1] < 2 or not bool(torch.isfinite(logits).all()):
            raise ValueError("The model must return at least two finite logits")
        return logits

    @torch.no_grad()
    def predict(self, chw_image: np.ndarray) -> tuple[int, torch.Tensor]:
        logits = self._logits(self._tensor(chw_image))
        return int(logits.argmax(dim=1).item()), logits

    @staticmethod
    def is_success(label: int, original_label: int, target_label: int | None) -> bool:
        return label != original_label if target_label is None else label == target_label

    def _input_gradient(self, image: np.ndarray, label: int, loss: str) -> np.ndarray:
        tensor = self._tensor(image).requires_grad_(True)
        logits = self._logits(tensor)
        if loss == "cross_entropy":
            score = F.cross_entropy(logits, torch.tensor([label], device=self.device))
        else:
            score = logits[0, label]
        gradient = torch.autograd.grad(score, tensor)[0]
        return gradient.detach().cpu().numpy()[0]

    def _margin_gradient(
        self, image: np.ndarray, original_label: int, target_label: int | None
    ) -> np.ndarray:
        tensor = self._tensor(image).requires_grad_(True)
        logits = self._logits(tensor)
        scores = logits.detach()[0].clone()
        if target_label is None:
            scores[original_label] = -torch.inf
            attack_label = int(scores.argmax().item())
            reference_label = original_label
        else:
            attack_label = target_label
            scores[target_label] = -torch.inf
            reference_label = int(scores.argmax().item())
        margin = logits[0, attack_label] - logits[0, reference_label]
        gradient = torch.autograd.grad(margin, tensor)[0]
        return gradient.detach().cpu().numpy()[0]

    def _ablate(
        self,
        original: np.ndarray,
        adversarial: np.ndarray,
        original_label: int,
        target_label: int | None,
    ) -> tuple[np.ndarray, int]:
        """Restore a feasible prefix of changed values, always using X0."""
        prediction, _ = self.predict(adversarial)
        if not self.is_success(prediction, original_label, target_label):
            return adversarial.copy(), 0
        changed = np.flatnonzero((adversarial != original).ravel())
        if not changed.size:
            return adversarial.copy(), 0
        scores = np.abs(self._input_gradient(adversarial, prediction, "logit")).ravel()
        order = changed[np.argsort(scores[changed], kind="stable")]
        low, high = 0, len(order)
        best = adversarial.copy()
        for _ in range(self.config.max_ablation_steps):
            if high - low <= 1:
                break
            middle = (low + high) // 2
            candidate = adversarial.copy()
            candidate.ravel()[order[:middle]] = original.ravel()[order[:middle]]
            prediction, _ = self.predict(candidate)
            if self.is_success(prediction, original_label, target_label):
                low = middle
                best = candidate.copy()
            else:
                high = middle
        return best, int(np.count_nonzero(adversarial != original) - np.count_nonzero(best != original))

    def __call__(
        self,
        image: np.ndarray,
        target_label: int | None = None,
        mask: np.ndarray | None = None,
    ) -> AttackResult:
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[-1] != 3 or array.dtype != np.uint8:
            raise ValueError("image must be an HWC RGB uint8 array")
        original = array.transpose(2, 0, 1).astype(np.int16).copy()
        current = original.copy()
        self.forward_calls = 0
        original_label, logits = self.predict(original)
        if target_label is not None:
            if not 0 <= target_label < logits.shape[1]:
                raise ValueError("target_label is outside the model's class range")
            if target_label == original_label:
                raise ValueError("target_label must differ from the original prediction")

        initial_gradient = self._input_gradient(original, original_label, "cross_entropy")
        if mask is None:
            count = max(1, math.ceil(original.size * (100 - self.config.mask_percentile) / 100))
            support = top_k_mask(np.abs(initial_gradient), count)
        else:
            support = np.asarray(mask, dtype=bool).copy()
            if support.shape != original.shape:
                raise ValueError("An explicit mask must have CHW shape matching the image")
        if self.config.norm == "L0":
            count = min(int(self.config.budget), int(np.count_nonzero(support)))
            support = top_k_mask(np.where(support, np.abs(initial_gradient), -1.0), count)

        status = "max_steps"
        iterations = 0
        prediction = original_label
        if self.config.budget == 0 or not bool(np.any(support)):
            status = "no_feasible_support"
        else:
            for iterations in range(1, self.config.max_steps + 1):
                gradient = self._margin_gradient(current, original_label, target_label)
                update, solve_status = solve_smt_step(gradient, support, self.config.solver_timeout_ms)
                if solve_status != "sat":
                    status = solve_status
                    break
                candidate = project_image(
                    current + update, original, self.config.norm, self.config.budget, support
                )
                if np.array_equal(candidate, current):
                    status = "no_progress"
                    break
                current = candidate
                prediction, _ = self.predict(current)
                if self.is_success(prediction, original_label, target_label):
                    status = "success"
                    break

        before_ablation = int(np.count_nonzero(current != original))
        restored = 0
        if self.config.ablation and self.is_success(prediction, original_label, target_label):
            current, restored = self._ablate(original, current, original_label, target_label)
        prediction, _ = self.predict(current)
        success = self.is_success(prediction, original_label, target_label)
        metrics = perturbation_metrics(original, current)
        measured = {"Linf": metrics["linf"], "L2": metrics["l2"], "L0": metrics["changed_values"]}
        if measured[self.config.norm] > self.config.budget + 1e-8:
            raise RuntimeError("The output violates the configured norm budget")
        return AttackResult(
            adversarial=current.transpose(1, 2, 0).astype(np.uint8),
            original_label=original_label,
            adversarial_label=prediction,
            target_label=target_label,
            success=success,
            status="success" if success else status,
            iterations=iterations,
            restored_values=restored,
            changed_before_ablation=before_ablation,
            changed_values=int(metrics["changed_values"]),
            linf=float(metrics["linf"]),
            l2=float(metrics["l2"]),
            model_forward_calls=self.forward_calls,
        )


LOGGER = logging.getLogger("spla")


def validate_external_path(value: str, label: str, must_exist: bool = True) -> Path:
    if value.strip() == "......" or not value.strip():
        raise ValueError(f"Set {label} at the top of this script or pass its command-line option")
    path = Path(value).expanduser().resolve()
    if must_exist and not path.exists():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def save_result(result: AttackResult, output_path: Path) -> None:
    """Write the final post-ablation image exactly once, using lossless PNG."""
    if output_path.suffix.lower() != ".png":
        raise ValueError("Adversarial images must be saved as PNG")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result.adversarial).save(output_path, format="PNG")


def natural_key(path: Path) -> tuple:
    return tuple((0, int(p)) if p.isdigit() else (1, p.lower()) for p in re.split(r"(\d+)", path.name))


def load_model(model_name: str, weights: Path, num_classes: int, device: torch.device) -> torch.nn.Module:
    from torchvision.models import get_model

    model = get_model(model_name, weights=None, num_classes=num_classes)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    if not isinstance(checkpoint, dict):
        raise ValueError("The weight file must contain a model state dictionary")
    checkpoint = {key.removeprefix("module."): value for key, value in checkpoint.items()}
    model.load_state_dict(checkpoint, strict=True)
    return model.to(device).eval()


def build_parser(norm: Norm, targeted: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"SPLA {norm} {'targeted' if targeted else 'untargeted'} attack")
    parser.add_argument("--input-dir", default=INPUT_DIRECTORY)
    parser.add_argument("--output-dir", default=OUTPUT_DIRECTORY)
    parser.add_argument("--weights", default=WEIGHT_PATH)
    parser.add_argument("--class-index", default=CLASS_INDEX_PATH)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    parser.add_argument("--budget", type=float, default=BUDGET)
    parser.add_argument("--steps", type=int, default=MAX_STEPS)
    parser.add_argument("--mask-percentile", type=float, default=MASK_PERCENTILE)
    parser.add_argument("--solver-timeout-ms", type=int, default=SOLVER_TIMEOUT_MS)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--max-images", type=int, default=MAX_IMAGES)
    parser.add_argument("--disable-ablation", action="store_true")
    if targeted:
        parser.add_argument("--target-class", type=int, default=TARGET_CLASS)
    return parser


def run_entrypoint(norm: Norm, targeted: bool) -> None:
    parser = build_parser(norm, targeted)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        input_dir = validate_external_path(args.input_dir, "INPUT_DIRECTORY")
        output_root = validate_external_path(args.output_dir, "OUTPUT_DIRECTORY", must_exist=False)
        weights = validate_external_path(args.weights, "WEIGHT_PATH")
        if not input_dir.is_dir() or not weights.is_file():
            raise ValueError("INPUT_DIRECTORY must be a directory and WEIGHT_PATH must be a file")
        if args.max_images is not None and args.max_images < 1:
            raise ValueError("max-images must be positive")
        if args.num_classes < 2:
            raise ValueError("num-classes must be at least two")
        target_label = args.target_class if targeted else None
        if targeted and not 0 <= target_label < args.num_classes:
            raise ValueError("target-class must be within the model class range")
        attack_config = AttackConfig(
            norm=norm, budget=args.budget, max_steps=args.steps,
            mask_percentile=args.mask_percentile, solver_timeout_ms=args.solver_timeout_ms,
            ablation=ENABLE_ABLATION and not args.disable_ablation,
            max_ablation_steps=MAX_ABLATION_STEPS,
        )
        class_names: dict[str, str] = {}
        if args.class_index != "......":
            class_path = validate_external_path(args.class_index, "CLASS_INDEX_PATH")
            class_names = json.loads(class_path.read_text(encoding="utf-8"))
            if not isinstance(class_names, dict):
                raise ValueError("The optional class index must be a JSON object")
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    files = sorted((p for p in input_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}), key=natural_key)
    if args.max_images is not None:
        files = files[:args.max_images]
    if not files:
        parser.error("No supported images were found in INPUT_DIRECTORY")
    stems = [p.stem.casefold() for p in files]
    if len(stems) != len(set(stems)):
        parser.error("Input filenames must have unique stems to avoid output collisions")

    model = load_model(args.model, weights, args.num_classes, device)
    attacker = SPLA(model, attack_config, device=device)
    mode = "targeted" if targeted else "untargeted"
    output_dir = output_root / norm / mode
    output_dir.mkdir(parents=True, exist_ok=True)
    attempts = successes = skipped = 0
    elapsed_total = 0.0
    LOGGER.info("Running %s %s on %s", norm, mode, device)
    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as report:
        for index, image_path in enumerate(files, 1):
            with Image.open(image_path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                image = image.resize(IMAGE_SIZE, resample=Image.Resampling.BILINEAR)
                array = np.asarray(image, dtype=np.uint8).copy()
            if targeted:
                original_label, _ = attacker.predict(array.transpose(2, 0, 1))
                if original_label == target_label:
                    skipped += 1
                    record = {"input": image_path.name, "status": "skipped_already_target", "target_label": target_label}
                    report.write(json.dumps(record) + "\n")
                    LOGGER.info("[%d/%d] %s: skipped (already target)", index, len(files), image_path.name)
                    continue
            started = time.perf_counter()
            result = attacker(array, target_label=target_label)
            elapsed = time.perf_counter() - started
            elapsed_total += elapsed
            attempts += 1
            successes += int(result.success)
            output_path = output_dir / (image_path.stem + ".png")
            save_result(result, output_path)
            # Convert scalar fields without copying the image array into JSON.
            record = {key: value for key, value in vars(result).items() if key != "adversarial"}
            record.update({"input": image_path.name, "output": output_path.name, "seconds": elapsed})
            if class_names:
                record["original_class_name"] = class_names.get(str(result.original_label), "")
                record["adversarial_class_name"] = class_names.get(str(result.adversarial_label), "")
            report.write(json.dumps(record, ensure_ascii=True) + "\n")
            report.flush()
            LOGGER.info("[%d/%d] %s: %s, L0=%d, Linf=%.3f, L2=%.3f", index, len(files), image_path.name, result.status, result.changed_values, result.linf, result.l2)
    summary = {
        "model": args.model, "mode": mode, "config": asdict(attack_config),
        "target_class": target_label, "selected_images": len(files),
        "attempted_images": attempts, "skipped_already_target": skipped,
        "successful_images": successes,
        "success_rate": successes / attempts if attempts else None,
        "attack_seconds": elapsed_total,
        "mean_seconds_per_attempt": elapsed_total / attempts if attempts else None,
        "budget_units": "8-bit intensity units for Linf/L2; channel-value count for L0",
        "mask": "initial original-label cross-entropy input-gradient magnitude",
        "ablation_ranking": "adversarial-label logit-gradient magnitude",
        "targeted_margin": "target logit minus strongest current non-target logit",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Finished: %d/%d successful; %d skipped", successes, attempts, skipped)


if __name__ == "__main__":
    run_entrypoint(norm=NORM, targeted=TARGETED)
