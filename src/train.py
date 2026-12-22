from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ActivityNetTALDataset, tal_collate_fn
from model import TemporalBoundaryModel

PARENT_DIR = Path.cwd() / ".."
ANNOTATIONS_FILE = "files/data/activitynet_1.3_annotations.json"
FEATURES_FOLDER = "files/data/fix_feat_100"
OUTPUT_DIR = "files/results"
EPOCHES = 150
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 2
SEED = 7
CONFIDENCE_POS_WEIGHT = 50.0
OFFSET_LOSS_WEIGHT = 1.0
GRAD_CLIP = 5.0
MAX_OFFSET_DISTANCE = 0.95

def parse_args():
	parser = argparse.ArgumentParser(
		description="Train the 100-position ActivityNet TAL model"
		)
	parser.add_argument("--normalize-features", action="store_true")
	parser.add_argument("--pin-memory", action="store_true")
	parser.add_argument(
		"--offset-mode",
		choices=("ground_truth", "predicted", "scheduled"),
		default="ground_truth",
		help="Use GT indices, model-selected indices, or switch at a chosen epoch.",
		)
	parser.add_argument(
		"--predicted-offset-start-epoch",
		type=int,
		default=20,
		help="In scheduled mode, use predicted candidates from this epoch onward.",
		)
	parser.add_argument("--predicted-max-candidates", type=int, default=30)
	parser.add_argument(
		"--val-offset-mode", choices=("ground_truth", "predicted"),
		default="ground_truth",
		help="Validation offset evaluation mode; GT is the stable default.",
		)
	parser.add_argument("--scheduler-patience", type=int, default=5)
	return parser.parse_args()


def set_seed(seed):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def current_offset_mode(args, epoch):
	if args.offset_mode == "scheduled":
		return ("predicted" if epoch >= args.predicted_offset_start_epoch else "ground_truth")
	return args.offset_mode


def masked_smooth_l1(prediction, target, mask):
	"""Average regression loss over selected positions only."""
	mask = mask.to(dtype=prediction.dtype)
	loss = nn.functional.smooth_l1_loss(prediction, target, reduction="none")
	return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def predicted_position_supervision(
	logits,
	coordinates_per_video,
	max_candidates=30,
):
	"""Match each GT boundary to a nearby model-selected locendex.
	Candidate selection is non-differentiable and uses detached probabilities.
	Offset predictions at the selected indices remain differentiable.
	Only GT boundaries within max_offset_distance of a selected index supervise
	the offset head. This respects the tanh offset range [-1,1].
	"""
	batch_size, temporal_length = logits.shape
	device = logits.device
	targets = torch.zeros_like(logits)
	masks = torch.zeros_like(logits)

	probabilities = torch.sigmoid(logits.detach())

	for b in range(batch_size):
		probs = probabilities[b]
		# Finding local maxima, including the endpoints.
		left = torch.cat([probs[:1], probs[:-1]])
		right = torch.cat([probs[1:], probs[-1:]])
		is_peak = (probs >= left) & (probs >= right)
		peak_indices = torch.nonzero(is_peak, as_tuple=False).flatten()

		if peak_indices.numel() == 0:
			peak_indices = torch.argmax(probs).view(1)

		# Keep the strongest local maxima.
		peak_scores = probs[peak_indices]
		count = min(max_candidates, peak_indices.numel())
		selected = peak_indices[torch.topk(peak_scores, k=count, largest=True).indices]

		gt_coordinates = coordinates_per_video[b].to(device)
		if gt_coordinates.numel() == 0:
			continue

		# For every GT boundary, find the closest selected candidate.
		distances = torch.abs(gt_coordinates[:, None] - selected.to(torch.float32)[None, :])
		nearest_column = distances.argmin(dim=1)
		nearest_distance = distances[
			torch.arange(gt_coordinates.numel(), device=device),
			nearest_column,
			]
		matched_indices = selected[nearest_column]
		valid = nearest_distance <= 0.5

		# Multiple GT boundaries can map to one selected candidate. Average
		# their offset targets rather than overwriting one another.
		for candidate_index in torch.unique(matched_indices[valid]):
			values = (
				gt_coordinates[
					valid & (matched_indices == candidate_index)
					] - candidate_index.to(torch.float32)
				)
			targets[b, candidate_index] = values.mean()
			masks[b, candidate_index] = 1.0

	return targets, masks


class BoundaryTALLoss(nn.Module):
	def __init__(
		self,
		confidence_pos_weight=CONFIDENCE_POS_WEIGHT,
		offset_loss_weight=OFFSET_LOSS_WEIGHT,
		predicted_max_candidates=30,
	):
		super().__init__()
		self.register_buffer("pos_weight", torch.tensor(float(confidence_pos_weight)))       
		self.bce = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
		self.offset_loss_weight = float(offset_loss_weight)
		self.predicted_max_candidates = int(predicted_max_candidates)
 
	def forward(self, predictions, batch, offset_mode="ground_truth"):
		start_conf = self.bce(predictions["start_logits"], batch["start_target"])
		end_conf = self.bce(predictions["end_logits"], batch["end_target"])
		confidence_loss = 0.5 * (start_conf + end_conf)

		if offset_mode == "ground_truth":
			start_target = batch["start_offset_target"]
			end_target = batch["end_offset_target"]
			start_mask = batch["start_offset_mask"]
			end_mask = batch["end_offset_mask"]
		elif offset_mode == "predicted":
			start_target, start_mask = predicted_position_supervision(
			predictions["start_logits"],
			batch["start_coordinates"],
			self.predicted_max_candidates,
			)
			end_target, end_mask = predicted_position_supervision(
			predictions["end_logits"],
			batch["end_coordinates"],
			self.predicted_max_candidates,
			)
		else:
			raise ValueError(f"Unknown offset mode: {offset_mode}")

		start_offset_loss = masked_smooth_l1(
			predictions["start_offsets"], start_target, start_mask
			)
		end_offset_loss = masked_smooth_l1(
			predictions["end_offsets"], end_target, end_mask
			)
		offset_loss = 0.5 * (start_offset_loss + end_offset_loss)
		total = confidence_loss + self.offset_loss_weight * offset_loss
		return {
			"total": total,
			"confidence": confidence_loss.detach(),
			"offset": offset_loss.detach(),
			"start_confidence": start_conf.detach(),
			"end_confidence": end_conf.detach(),
			"start_offset": start_offset_loss.detach(),
			"end_offset": end_offset_loss.detach(),
			"start_offset_count": start_mask.sum().detach(),
			"end_offset_count": end_mask.sum().detach(),
			}


def move_batch(batch, device):
	moved = {}
	for key, value in batch.items():
		if torch.is_tensor(value):
			moved[key] = value.to(device, non_blocking=True)
		elif key in {"start_coordinates", "end_coordinates"}:
			moved[key] = [item.to(device, non_blocking=True) for item in value]
		else:
			moved[key] = value
	return moved


def gradient_group_norms(model):
	"""Return one global gradient L2 norm per major model component."""
	groups = {
		"bilstm": [],
		"transformer": [],
		"fusion_classifier": [],
		"offset_refiner": [],
	}
	for name, parameter in model.named_parameters():
		if parameter.grad is None:
			continue
		if name.startswith(("bilstm.", "lstm_input_norm.", "lstm_output_norm.")):
			groups["bilstm"].append(parameter.grad.detach())
		elif name.startswith(("transformer_", "transformer_blocks.")):
			groups["transformer"].append(parameter.grad.detach())
		elif name.startswith(("fusion_norm.", "temporal_fusion.", "boundary_classifier.")):
			groups["fusion_classifier"].append(parameter.grad.detach())
		elif name.startswith("offset_refiner."):
			groups["offset_refiner"].append(parameter.grad.detach())

	result = {}
	for group_name, gradients in groups.items():
		if gradients:
			result[group_name] = torch.sqrt(
				sum(torch.sum(gradient.float() ** 2) for gradient in gradients)
			).item()
		else:
			result[group_name] = 0.0
	return result


def run_epoch(
	model,
	loader,
	criterion,
	device,
	offset_mode,
	optimizer=None,
):
	training = optimizer is not None
	model.train(training)

	metric_keys = (
		"total", "confidence", "offset", "start_confidence",
		"end_confidence", "start_offset", "end_offset",
	)
	totals = {key: 0.0 for key in metric_keys}
	sample_count = 0
	start_offset_count = 0.0
	end_offset_count = 0.0

	# Probability statistics are accumulated over all temporal positions.
	probability_sums = {
		"start_pos": 0.0, "start_neg": 0.0,
		"end_pos": 0.0, "end_neg": 0.0,
		"start_max": 0.0, "end_max": 0.0,
	}
	probability_counts = {key: 0 for key in ("start_pos", "start_neg", "end_pos", "end_neg")}
	gradient_sums = {
		"bilstm": 0.0, "transformer": 0.0,
		"fusion_classifier": 0.0, "offset_refiner": 0.0,
	}
	gradient_batches = 0

	for batch in loader:
		batch = move_batch(batch, device)
		features = batch["features"]

		if training:
			optimizer.zero_grad(set_to_none=True)

		with torch.set_grad_enabled(training):
			predictions = model(features)
			losses = criterion(predictions, batch, offset_mode=offset_mode)

			if training:
				losses["total"].backward()
				# Measure component gradients before clipping, once per batch.
				batch_gradients = gradient_group_norms(model)
				for key, value in batch_gradients.items():
					gradient_sums[key] += value
				gradient_batches += 1
				if GRAD_CLIP > 0:
					nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
				optimizer.step()

		# Track probability at GT boundary positions separately from background.
		with torch.no_grad():
			for label, logits, target in (
				("start", predictions["start_logits"], batch["start_target"]),
				("end", predictions["end_logits"], batch["end_target"]),
			):
				probabilities = torch.sigmoid(logits.detach())
				positive_mask = target > 0.5
				negative_mask = ~positive_mask
				for suffix, mask in (("pos", positive_mask), ("neg", negative_mask)):
					key = f"{label}_{suffix}"
					count = int(mask.sum().item())
					if count:
						probability_sums[key] += probabilities[mask].sum().item()
						probability_counts[key] += count
				probability_sums[f"{label}_max"] += probabilities.max(dim=1).values.sum().item()

		batch_size = features.size(0)
		sample_count += batch_size
		for key in metric_keys:
			totals[key] += losses[key].item() * batch_size
		start_offset_count += losses["start_offset_count"].item()
		end_offset_count += losses["end_offset_count"].item()

	if sample_count == 0:
		raise RuntimeError("DataLoader produced no batches")

	metrics = {key: value / sample_count for key, value in totals.items()}
	metrics["start_offset_count"] = start_offset_count
	metrics["end_offset_count"] = end_offset_count
	for key in ("start_pos", "start_neg", "end_pos", "end_neg"):
		count = probability_counts[key]
		metrics[f"{key}_prob"] = probability_sums[key] / count if count else float("nan")
	metrics["start_max_prob"] = probability_sums["start_max"] / sample_count
	metrics["end_max_prob"] = probability_sums["end_max"] / sample_count
	for key, value in gradient_sums.items():
		metrics[f"grad_{key}"] = value / gradient_batches if gradient_batches else float("nan")
	return metrics


def save_checkpoint(
	checkpoint_path, model, optimizer, scheduler, epoch, best_val_loss, args
):
	checkpoint_path = Path(checkpoint_path)
	checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
	torch.save(
		{
		"epoch": epoch,
		"model_state_dict": model.state_dict(),
		"optimizer_state_dict": optimizer.state_dict(),
		#"scheduler_state_dict": scheduler.state_dict(),
		"best_val_loss": best_val_loss,
		"args": vars(args),
		},
		checkpoint_path,
	)


def load_checkpoint(path, model, optimizer, scheduler, device):
	try:
		state = torch.load(path, map_location=device, weights_only=False)
	except TypeError:
		state = torch.load(path, map_location=device)

	model.load_state_dict(state["model_state_dict"])
	if "optimizer_state_dict" in state:
		optimizer.load_state_dict(state["optimizer_state_dict"])
	#if "scheduler_state_dict" in state:
		#scheduler.load_state_dict(state["scheduler_state_dict"])

	next_epoch = int(state.get("epoch", 0)) + 1
	best = float(state.get("best_val_loss", float("inf")))
	print(
		f"[Resume] {path} | next epoch={next_epoch} | "
		f"best validation loss={best:.6f}"
		)
	return next_epoch, best


def main():
	args = parse_args()
	set_seed(SEED)

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"[Device] {device}")
	if device.type == "cuda":
		print(f"[GPU] {torch.cuda.get_device_name(0)}")

	train_data = ActivityNetTALDataset(
		PARENT_DIR/ANNOTATIONS_FILE,
		PARENT_DIR/FEATURES_FOLDER,
		subset="training",
		normalize_features=args.normalize_features,
		)
	val_data = ActivityNetTALDataset(
		PARENT_DIR/ANNOTATIONS_FILE,
		PARENT_DIR/FEATURES_FOLDER,
		subset="validation",
		normalize_features=args.normalize_features,
		)
	loader_options = {
		"batch_size": BATCH_SIZE,
		"collate_fn": tal_collate_fn,
		"pin_memory": device.type == "cuda" and args.pin_memory,
		"num_workers" : NUM_WORKERS 
		}
	if NUM_WORKERS > 0:
		loader_options['persistent_workers'] = True
	train_loader = DataLoader(train_data, shuffle=True, drop_last=False, **loader_options)
	val_loader = DataLoader(val_data, shuffle=False, drop_last=False, **loader_options)
	
	model = TemporalBoundaryModel().to(device)
	criterion = BoundaryTALLoss().to(device)
	optimizer = torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE,weight_decay=WEIGHT_DECAY)
	"""
	scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
		optimizer,
		mode="min",
		factor=0.5,
		patience=args.scheduler_patience,
		min_lr=1e-7,
		)
	"""
	output_dir = PARENT_DIR / OUTPUT_DIR 
	output_dir.mkdir(parents=True, exist_ok=True)

	start_epoch = 1
	best_val_loss = float("inf")
	result_path = output_dir / 'last.pth'
	if result_path.is_file():
		start_epoch, best_val_loss = load_checkpoint(
			result_path, model, optimizer, None, device
		)

	trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
	print(
		f"[Setup] train videos={len(train_data)} | validation videos={len(val_data)} | "
		f"parameters={trainable_parameters:,}"
		)

	for epoch in range(start_epoch, EPOCHES + 1):
		offset_mode = current_offset_mode(args, epoch)
		
		train_metrics = run_epoch(
			model,
			train_loader,
			criterion,
			device,
			offset_mode=offset_mode,
			optimizer=optimizer,
			)
		val_metrics = run_epoch(
			model,
			val_loader,
			criterion,
			device,
			offset_mode=args.val_offset_mode,
			)

		#scheduler.step(val_metrics["total"])
		learning_rate = optimizer.param_groups[0]["lr"]

		print(
			f"\nEpoch {epoch:03d}/{EPOCHES:03d} | lr={learning_rate:.2e} "
			f"| train={train_metrics['total']:.4f} "
			f"(boundary={train_metrics['confidence']:.4f}, offset={train_metrics['offset']:.4f}) "
			f"| val={val_metrics['total']:.4f} "
			f"(boundary={val_metrics['confidence']:.4f}, offset={val_metrics['offset']:.4f})\n"
			f"  Train P(start/end): pos={train_metrics['start_pos_prob']:.3f}/{train_metrics['end_pos_prob']:.3f}, "
			f"neg={train_metrics['start_neg_prob']:.4f}/{train_metrics['end_neg_prob']:.4f}, "
			f"max={train_metrics['start_max_prob']:.3f}/{train_metrics['end_max_prob']:.3f}\n"
			f"  Valid P(start/end): pos={val_metrics['start_pos_prob']:.3f}/{val_metrics['end_pos_prob']:.3f}, "
			f"neg={val_metrics['start_neg_prob']:.4f}/{val_metrics['end_neg_prob']:.4f}, "
			f"max={val_metrics['start_max_prob']:.3f}/{val_metrics['end_max_prob']:.3f}\n"
			f"  Grad norms (train): LSTM={train_metrics['grad_bilstm']:.2e}, "
			f"Transformer={train_metrics['grad_transformer']:.2e}, "
			f"Fusion={train_metrics['grad_fusion_classifier']:.2e}, "
			f"Offset={train_metrics['grad_offset_refiner']:.2e}\n"
			f"  Offset matches: start={train_metrics['start_offset_count']:.0f}, "
			f"end={train_metrics['end_offset_count']:.0f}"
		)

		if val_metrics["total"] < best_val_loss:
			best_val_loss = val_metrics["total"]
			save_checkpoint(
			output_dir / "best.pth",
			model, optimizer, None, epoch, best_val_loss, args,
			)
		print(f"  [Best] validation loss={best_val_loss:.6f}")

		save_checkpoint(
			output_dir / "last.pth",
			model, optimizer, None, epoch, best_val_loss, args,
			)

	print(f"\nFinished. Best validation loss: {best_val_loss:.6f}")
	print(f"Checkpoints saved in: {output_dir.resolve()}")


if __name__ == "__main__":
	main()

