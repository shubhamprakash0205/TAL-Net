from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import ActivityNetTALDataset, tal_collate_fn
from model import TemporalBoundaryModel


TEMPORAL_LENGTH = 100
BOUNDARY_SCALE = TEMPORAL_LENGTH - 1
DEFAULT_ANNOTATIONS = "files/data/activitynet_1.3_annotations.json"
DEFAULT_FEATURES = "files/data/fix_feat_100"
DEFAULT_CHECKPOINT = "files/results/best_6.pth"
DEFAULT_OUTPUT = "files/results/predictions/best"


def parse_args():
	parser = argparse.ArgumentParser(
		description="Run inference and validation analysis for the 100-position TAL model."
	)
	parser.add_argument("--annotations", type=str, default=DEFAULT_ANNOTATIONS)
	parser.add_argument("--features", type=str, default=DEFAULT_FEATURES)
	parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
	parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT)
	parser.add_argument("--subset", type=str, default="validation")
	parser.add_argument("--batch-size", type=int, default=16)
	parser.add_argument("--num-workers", type=int, default=0)
	parser.add_argument("--pin-memory", action="store_true")
	parser.add_argument("--normalize-features", action="store_true")
	parser.add_argument("--boundary-threshold", type=float, default=0.05)
	parser.add_argument("--max-boundary-candidates", type=int, default=20)
	parser.add_argument("--max-proposals", type=int, default=200)
	parser.add_argument("--nms-iou", type=float, default=0.5)
	parser.add_argument("--top-k-recall", type=int, nargs="+", default=[10, 50, 100, 200])
	parser.add_argument("--sample-videos", type=int, default=10)
	parser.add_argument("--positive-weight", type=float, default=50.0,
		help="Must match the positive weight used during training (latest train.py: 50).")
	parser.add_argument("--histogram-bins", type=int, default=20)
	parser.add_argument("--boundary-tolerances", type=float, nargs="+", default=[0.5, 1.0, 2.0],
		help="Matching tolerances in the 0..99 temporal coordinate system.")
	parser.add_argument("--skip-train-stats", action="store_true",
		help="Skip scanning the training annotations for dataset statistics.")
	return parser.parse_args()


def resolve_path(path_string):
	path = Path(path_string).expanduser()
	if path.is_absolute():
		return path
	cwd = Path.cwd()
	if cwd.name == "src":
		cwd = cwd.parent
	return (cwd / path).resolve()


def load_checkpoint(checkpoint_path, device):
	try:
		checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
	except TypeError:
		checkpoint = torch.load(checkpoint_path, map_location=device)
	if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
		state_dict = checkpoint["model_state_dict"]
		epoch = checkpoint.get("epoch", "unknown")
		best_val_loss = checkpoint.get("best_val_loss")
	else:
		state_dict = checkpoint
		epoch, best_val_loss = "unknown", None
	# Infer BiLSTM hidden size from its input-weight tensor (4 gates per direction).
	weight = state_dict.get("bilstm.weight_ih_l0")
	if weight is None or weight.shape[0] % 4:
		raise ValueError("Checkpoint does not contain a recognizable BiLSTM weight tensor.")
	hidden_per_direction = int(weight.shape[0] // 4)
	model = TemporalBoundaryModel(lstm_hidden_per_direction=hidden_per_direction).to(device)
	model.load_state_dict(state_dict, strict=True)
	return model, epoch, best_val_loss


def count_parameters(model):
	return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def masked_smooth_l1(prediction, target, mask):
	mask = mask.to(dtype=prediction.dtype)
	loss = F.smooth_l1_loss(prediction, target, reduction="none")
	return (loss * mask).sum() / mask.sum().clamp_min(1.0)


def calculate_validation_losses(predictions, batch, positive_weight=50.0):
	"""Validation loss using the same positive weight as the training run."""
	pos_weight = predictions["start_logits"].new_tensor(float(positive_weight))
	start_bce = F.binary_cross_entropy_with_logits(
		predictions["start_logits"], batch["start_target"], pos_weight=pos_weight
	)
	end_bce = F.binary_cross_entropy_with_logits(
		predictions["end_logits"], batch["end_target"], pos_weight=pos_weight
	)
	boundary_loss = 0.5 * (start_bce + end_bce)
	start_offset = masked_smooth_l1(
		predictions["start_offsets"], batch["start_offset_target"], batch["start_offset_mask"]
	)
	end_offset = masked_smooth_l1(
		predictions["end_offsets"], batch["end_offset_target"], batch["end_offset_mask"]
	)
	offset_loss = 0.5 * (start_offset + end_offset)
	return {"total": boundary_loss + offset_loss, "boundary": boundary_loss, "offset": offset_loss}


def summarize_values(values):
	values = np.asarray(values, dtype=np.float64)
	if values.size == 0:
		return {"count": 0}
	quantiles = np.quantile(values, [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0])
	return {
		"count": int(values.size), "mean": float(values.mean()), "std": float(values.std()),
		"min": float(quantiles[0]), "p10": float(quantiles[1]), "p25": float(quantiles[2]),
		"median": float(quantiles[3]), "p75": float(quantiles[4]), "p90": float(quantiles[5]),
		"p95": float(quantiles[6]), "p99": float(quantiles[7]), "max": float(quantiles[8]),
	}


def dataset_statistics(dataset):
	"""Summarize annotation counts, durations, and temporal overlap patterns."""
	segment_counts, durations, relative_durations = [], [], []
	start_coords, end_coords = [], []
	overlap_video_count = nested_video_count = overlap_pair_count = 0
	for sample in dataset.samples:
		segments = np.asarray(sample["segments"], dtype=np.float64).reshape(-1, 2)
		segment_counts.append(int(len(segments)))
		video_duration = float(sample["duration"])
		if len(segments):
			seg_durations = np.maximum(segments[:, 1] - segments[:, 0], 0.0) / BOUNDARY_SCALE * video_duration
			durations.extend(seg_durations.tolist())
			if video_duration > 0:
				relative_durations.extend((seg_durations / video_duration).tolist())
			start_coords.extend(segments[:, 0].tolist())
			end_coords.extend(segments[:, 1].tolist())
		video_has_overlap = video_has_nested = False
		for i in range(len(segments)):
			for j in range(i + 1, len(segments)):
				a, b = segments[i], segments[j]
				intersection = min(a[1], b[1]) - max(a[0], b[0])
				if intersection > 1e-9:
					overlap_pair_count += 1
					video_has_overlap = True
					if ((a[0] <= b[0] and a[1] >= b[1]) or
						(b[0] <= a[0] and b[1] >= a[1])):
						video_has_nested = True
		if video_has_overlap:
			overlap_video_count += 1
		if video_has_nested:
			nested_video_count += 1
	return {
		"subset": dataset.subset, "video_count": len(dataset),
		"videos_with_zero_segments": int(sum(x == 0 for x in segment_counts)),
		"videos_with_segments": int(sum(x > 0 for x in segment_counts)),
		"segments_per_video": summarize_values(segment_counts),
		"total_segments": int(sum(segment_counts)),
		"segment_duration_seconds": summarize_values(durations),
		"segment_duration_fraction_of_video": summarize_values(relative_durations),
		"start_coordinate_0_to_99": summarize_values(start_coords),
		"end_coordinate_0_to_99": summarize_values(end_coords),
		"overlap_pair_count": overlap_pair_count,
		"videos_with_overlapping_segments": overlap_video_count,
		"videos_with_nested_segments": nested_video_count,
		"overlap_video_fraction": overlap_video_count / max(len(dataset), 1),
		"nested_video_fraction": nested_video_count / max(len(dataset), 1),
	}


def match_boundary_points(predicted, ground_truth, tolerance):
	"""Score-sorted one-to-one matching in temporal coordinates [0,99]."""
	predicted = sorted(predicted, key=lambda item: item[1], reverse=True)
	used = set()
	tp = 0
	for coordinate, _score in predicted:
		if not ground_truth:
			continue
		distances = [abs(coordinate - gt) if i not in used else float("inf")
			for i, gt in enumerate(ground_truth)]
		best = int(np.argmin(distances))
		if distances[best] <= tolerance:
			used.add(best)
			tp += 1
	fp = len(predicted) - tp
	fn = len(ground_truth) - tp
	precision = tp / max(tp + fp, 1)
	recall = tp / max(tp + fn, 1)
	f1 = 2 * precision * recall / max(precision + recall, 1e-12)
	return {"ground_truth_count": len(ground_truth), "predicted_count": len(predicted),
		"matched_count": tp, "false_positive_count": fp, "false_negative_count": fn,
		"precision": precision, "recall": recall, "f1": f1}


def boundary_level_metrics(predicted_by_video, ground_truth, tolerances):
	results = {}
	for tolerance in tolerances:
		per_type = {}
		for boundary_type in ("start", "end"):
			counts = {key: 0 for key in ("ground_truth_count", "predicted_count", "matched_count", "false_positive_count", "false_negative_count")}
			for video_id, gt_segments in ground_truth.items():
				gt_points = [segment[0 if boundary_type == "start" else 1] for segment in gt_segments]
				predicted_points = predicted_by_video.get(video_id, {}).get(boundary_type, [])
				per_video = match_boundary_points(predicted_points, gt_points, tolerance)
				for key in counts:
					counts[key] += per_video[key]
			precision = counts["matched_count"] / max(counts["predicted_count"], 1)
			recall = counts["matched_count"] / max(counts["ground_truth_count"], 1)
			f1 = 2 * precision * recall / max(precision + recall, 1e-12)
			counts.update({"precision": precision, "recall": recall, "f1": f1})
			per_type[boundary_type] = counts
		results[f"tolerance_{tolerance:g}_coordinates"] = per_type
	return results


def probability_diagnostics(probability_values, histogram_bins):
	"""Summaries and normalized histogram counts for GT-positive/background positions."""
	result = {}
	histogram_rows = []
	for boundary_name, groups in probability_values.items():
		result[boundary_name] = {}
		for group_name, values in groups.items():
			values = np.asarray(values, dtype=np.float64)
			result[boundary_name][group_name] = summarize_values(values)
			counts, edges = np.histogram(values, bins=histogram_bins, range=(0.0, 1.0))
			total = max(int(counts.sum()), 1)
			for index, count in enumerate(counts):
				histogram_rows.append({
					"boundary": boundary_name, "group": group_name,
					"bin_left": float(edges[index]), "bin_right": float(edges[index + 1]),
					"count": int(count), "fraction": float(count / total),
				})
	return result, histogram_rows


def write_probability_histograms(path, rows):
	with path.open("w", newline="", encoding="utf-8") as file:
		writer = csv.DictWriter(file, fieldnames=["boundary", "group", "bin_left", "bin_right", "count", "fraction"])
		writer.writeheader()
		writer.writerows(rows)


def local_peak_indices(probabilities, threshold, max_candidates):
	left = torch.cat((probabilities[:1], probabilities[:-1]))
	right = torch.cat((probabilities[1:], probabilities[-1:]))
	is_peak = (probabilities >= left) & (probabilities >= right)
	indices = torch.nonzero(is_peak & (probabilities >= threshold), as_tuple=False).flatten()

	if indices.numel() == 0:
		indices = torch.argmax(probabilities).view(1)

	scores = probabilities[indices]
	keep_count = min(int(max_candidates), int(indices.numel()))
	order = torch.topk(scores, k=keep_count, largest=True).indices
	indices = indices[order]
	return indices


def temporal_iou(segment_a, segment_b):
	intersection = max(0.0, min(segment_a[1], segment_b[1]) - max(segment_a[0], segment_b[0]))
	union = max(segment_a[1], segment_b[1]) - min(segment_a[0], segment_b[0])
	if union <= 0.0:
		return 0.0
	return intersection / union


def temporal_nms(proposals, iou_threshold, max_proposals):
	proposals = sorted(proposals, key=lambda item: item["score"], reverse=True)
	kept = []
	while proposals and len(kept) < max_proposals:
		best = proposals.pop(0)
		kept.append(best)
		proposals = [
			item for item in proposals
			if temporal_iou(best["segment_seconds"], item["segment_seconds"]) <= iou_threshold
		]
	return kept


def decode_video_predictions(
	start_logits,
	end_logits,
	start_offsets,
	end_offsets,
	duration,
	boundary_threshold,
	max_boundary_candidates,
	max_proposals,
	nms_iou,
):
	start_probabilities = torch.sigmoid(start_logits).detach().cpu()
	end_probabilities = torch.sigmoid(end_logits).detach().cpu()
	start_offsets = start_offsets.detach().cpu()
	end_offsets = end_offsets.detach().cpu()

	start_indices = local_peak_indices(
		start_probabilities, boundary_threshold, max_boundary_candidates
	)
	end_indices = local_peak_indices(
		end_probabilities, boundary_threshold, max_boundary_candidates
	)

	start_candidates = []
	for index in start_indices.tolist():
		coordinate = float(np.clip(index + float(start_offsets[index]), 0.0, BOUNDARY_SCALE))
		start_candidates.append((coordinate, float(start_probabilities[index]), index))

	end_candidates = []
	for index in end_indices.tolist():
		coordinate = float(np.clip(index + float(end_offsets[index]), 0.0, BOUNDARY_SCALE))
		end_candidates.append((coordinate, float(end_probabilities[index]), index))

	proposals = []
	for start_coordinate, start_score, start_index in start_candidates:
		for end_coordinate, end_score, end_index in end_candidates:
			if end_coordinate <= start_coordinate:
				continue

			start_seconds = start_coordinate / BOUNDARY_SCALE * duration
			end_seconds = end_coordinate / BOUNDARY_SCALE * duration
			if end_seconds <= start_seconds:
				continue

			score = float(np.sqrt(start_score * end_score))
			proposals.append({
				"start": start_seconds,
				"end": end_seconds,
				"score": score,
				"start_coordinate": start_coordinate,
				"end_coordinate": end_coordinate,
				"start_index": int(start_index),
				"end_index": int(end_index),
				"segment_seconds": [start_seconds, end_seconds],
			})

	return temporal_nms(proposals, nms_iou, max_proposals)


def average_precision_for_threshold(all_predictions, ground_truth, threshold):
	"""Class-agnostic temporal AP with one-to-one GT matching per video."""
	gt_count = sum(len(segments) for segments in ground_truth.values())
	if gt_count == 0:
		return float("nan"), 0

	predictions = []
	for video_id, video_predictions in all_predictions.items():
		for prediction in video_predictions:
			predictions.append((prediction["score"], video_id, prediction["segment_seconds"]))
	predictions.sort(key=lambda item: item[0], reverse=True)

	matched = {video_id: np.zeros(len(segments), dtype=bool) for video_id, segments in ground_truth.items()}
	true_positives = np.zeros(len(predictions), dtype=np.float64)
	false_positives = np.zeros(len(predictions), dtype=np.float64)

	for prediction_index, (_, video_id, predicted_segment) in enumerate(predictions):
		gt_segments = ground_truth.get(video_id, [])
		best_iou = 0.0
		best_gt_index = -1
		for gt_index, gt_segment in enumerate(gt_segments):
			if matched[video_id][gt_index]:
				continue
			iou = temporal_iou(predicted_segment, gt_segment)
			if iou > best_iou:
				best_iou = iou
				best_gt_index = gt_index

		if best_gt_index >= 0 and best_iou >= threshold:
			true_positives[prediction_index] = 1.0
			matched[video_id][best_gt_index] = True
		else:
			false_positives[prediction_index] = 1.0

	if len(predictions) == 0:
		return 0.0, 0

	cumulative_tp = np.cumsum(true_positives)
	cumulative_fp = np.cumsum(false_positives)
	recall = cumulative_tp / max(gt_count, 1)
	precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)

	# VOC-style interpolated AP.
	mrec = np.concatenate(([0.0], recall, [1.0]))
	mpre = np.concatenate(([0.0], precision, [0.0]))
	for index in range(len(mpre) - 2, -1, -1):
		mpre[index] = max(mpre[index], mpre[index + 1])
	changes = np.where(mrec[1:] != mrec[:-1])[0]
	ap = np.sum((mrec[changes + 1] - mrec[changes]) * mpre[changes + 1])
	return float(ap), len(predictions)


def recall_at_k(all_predictions, ground_truth, k, threshold):
	matched_total = 0
	gt_total = sum(len(segments) for segments in ground_truth.values())
	for video_id, gt_segments in ground_truth.items():
		predictions = sorted(
			all_predictions.get(video_id, []),
			key=lambda item: item["score"],
			reverse=True,
		)[:k]
		used = set()
		for gt_segment in gt_segments:
			best_iou = 0.0
			best_index = -1
			for prediction_index, prediction in enumerate(predictions):
				if prediction_index in used:
					continue
				iou = temporal_iou(prediction["segment_seconds"], gt_segment)
				if iou > best_iou:
					best_iou = iou
					best_index = prediction_index
			if best_index >= 0 and best_iou >= threshold:
				used.add(best_index)
				matched_total += 1
	return matched_total / max(gt_total, 1)


def write_outputs(output_dir, predictions_by_video, metrics, args):
	output_dir.mkdir(parents=True, exist_ok=True)

	json_path = output_dir / "predictions.json"
	serializable = {}
	for video_id, predictions in predictions_by_video.items():
		serializable[video_id] = [
			{
				"segment": prediction["segment_seconds"],
				"score": prediction["score"],
				"start_coordinate": prediction["start_coordinate"],
				"end_coordinate": prediction["end_coordinate"],
				"start_index": prediction["start_index"],
				"end_index": prediction["end_index"],
			}
			for prediction in predictions
		]
	with json_path.open("w", encoding="utf-8") as file:
		json.dump(serializable, file, indent=2)

	csv_path = output_dir / "predictions.csv"
	with csv_path.open("w", newline="", encoding="utf-8") as file:
		writer = csv.writer(file)
		writer.writerow(["video_id", "start_seconds", "end_seconds", "score", "start_index", "end_index"])
		for video_id, predictions in predictions_by_video.items():
			for prediction in predictions:
				writer.writerow([
					video_id,
					prediction["start"],
					prediction["end"],
					prediction["score"],
					prediction["start_index"],
					prediction["end_index"],
				])

	metrics_path = output_dir / "metrics.json"
	with metrics_path.open("w", encoding="utf-8") as file:
		json.dump(metrics, file, indent=2)

	print(f"[Saved] {json_path}")
	print(f"[Saved] {csv_path}")
	print(f"[Saved] {metrics_path}")


def main():
	args = parse_args()
	annotations_path = resolve_path(args.annotations)
	features_path = resolve_path(args.features)
	checkpoint_path = resolve_path(args.checkpoint)
	output_dir = resolve_path(args.output_dir)

	if not checkpoint_path.is_file():
		raise FileNotFoundError(
			f"Checkpoint not found: {checkpoint_path}. Pass --checkpoint with the path to best.pth."
		)

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"[Device] {device}")
	if device.type == "cuda":
		print(f"[GPU] {torch.cuda.get_device_name(0)}")

	dataset = ActivityNetTALDataset(
		annotations_path,
		features_path,
		subset=args.subset,
		normalize_features=args.normalize_features,
	)
	dataset_stats = {args.subset: dataset_statistics(dataset)}
	if args.subset != "training" and not args.skip_train_stats:
		train_dataset_for_stats = ActivityNetTALDataset(
			annotations_path, features_path, subset="training",
			normalize_features=args.normalize_features,
		)
		dataset_stats["training"] = dataset_statistics(train_dataset_for_stats)
	loader_options = {
		"batch_size": args.batch_size,
		"shuffle": False,
		"num_workers": args.num_workers,
		"pin_memory": device.type == "cuda" and args.pin_memory,
		"collate_fn": tal_collate_fn,
	}
	if args.num_workers > 0:
		loader_options["persistent_workers"] = True
		loader_options["prefetch_factor"] = 2
	loader = DataLoader(dataset, **loader_options)

	model, epoch, best_val_loss = load_checkpoint(checkpoint_path, device)
	model.eval()

	print(f"[Checkpoint] {checkpoint_path}")
	print(f"[Checkpoint epoch] {epoch}")
	if best_val_loss is not None:
		print(f"[Checkpoint best validation loss] {float(best_val_loss):.6f}")
	print(f"[Trainable parameters] {count_parameters(model):,}")
	print(f"[Videos] {len(dataset)}")

	loss_totals = {"total": 0.0, "boundary": 0.0, "offset": 0.0}
	sample_count = 0
	predictions_by_video = {}
	ground_truth = {}
	video_diagnostics = []
	predicted_boundaries = {}
	probability_values = {
		"start": {"gt_positive": [], "background": []},
		"end": {"gt_positive": [], "background": []},
	}

	with torch.inference_mode():
		for batch_index, batch in enumerate(loader):
			features = batch["features"].to(device, non_blocking=True)
			predictions = model(features)
			device_batch = {
				key: value.to(device, non_blocking=True)
				for key, value in batch.items()
				if torch.is_tensor(value)
			}
			losses = calculate_validation_losses(predictions, device_batch, positive_weight=args.positive_weight)
			batch_size = features.shape[0]
			sample_count += batch_size
			for key in loss_totals:
				loss_totals[key] += float(losses[key]) * batch_size

			for index, video_id in enumerate(batch["video_ids"]):
				duration = float(batch["duration"][index])
				video_predictions = decode_video_predictions(
					predictions["start_logits"][index],
					predictions["end_logits"][index],
					predictions["start_offsets"][index],
					predictions["end_offsets"][index],
					duration,
					args.boundary_threshold,
					args.max_boundary_candidates,
					args.max_proposals,
					args.nms_iou,
				)
				predictions_by_video[video_id] = video_predictions
				gt_segments_coordinates = batch["segments"][index].cpu().numpy().reshape(-1, 2).tolist()
				gt_segments = [[float(start) / BOUNDARY_SCALE * duration,
					float(end) / BOUNDARY_SCALE * duration]
					for start, end in gt_segments_coordinates]
				ground_truth[video_id] = gt_segments
				# Boundary metrics use decoded candidate points before segment pairing/NMS.
				start_probs = torch.sigmoid(predictions["start_logits"][index]).detach().cpu()
				end_probs = torch.sigmoid(predictions["end_logits"][index]).detach().cpu()
				start_idx = local_peak_indices(start_probs, args.boundary_threshold, args.max_boundary_candidates)
				end_idx = local_peak_indices(end_probs, args.boundary_threshold, args.max_boundary_candidates)
				start_points = [(float(np.clip(int(i) + float(predictions["start_offsets"][index, i].cpu()), 0, BOUNDARY_SCALE)), float(start_probs[i])) for i in start_idx]
				end_points = [(float(np.clip(int(i) + float(predictions["end_offsets"][index, i].cpu()), 0, BOUNDARY_SCALE)), float(end_probs[i])) for i in end_idx]
				predicted_boundaries[video_id] = {"start": start_points, "end": end_points}

				start_probabilities = torch.sigmoid(predictions["start_logits"][index]).cpu()
				end_probabilities = torch.sigmoid(predictions["end_logits"][index]).cpu()
				start_target = batch["start_target"][index].cpu()
				end_target = batch["end_target"][index].cpu()
				for name, probs, target in (
					("start", start_probabilities, start_target),
					("end", end_probabilities, end_target),
				):
					positive_mask = target > 0.5
					negative_mask = ~positive_mask
					probability_values[name]["gt_positive"].extend(probs[positive_mask].tolist())
					probability_values[name]["background"].extend(probs[negative_mask].tolist())
				start_top = torch.topk(start_probabilities, k=min(10, TEMPORAL_LENGTH)).values.tolist()
				end_top = torch.topk(end_probabilities, k=min(10, TEMPORAL_LENGTH)).values.tolist()
				video_diagnostics.append({
					"video_id": video_id,
					"ground_truth_count": len(gt_segments),
					"prediction_count": len(video_predictions),
					"max_start_probability": float(start_probabilities.max()),
					"max_end_probability": float(end_probabilities.max()),
					"top10_start_probabilities": start_top,
					"top10_end_probabilities": end_top,
				})

			if (batch_index + 1) % 50 == 0 or batch_index + 1 == len(loader):
				print(f"[Inference] batches {batch_index + 1}/{len(loader)}")

	average_losses = {
		key: value / max(sample_count, 1)
		for key, value in loss_totals.items()
	}
	probability_summary, histogram_rows = probability_diagnostics(probability_values, args.histogram_bins)
	metrics = {
		"subset": args.subset,
		"checkpoint": str(checkpoint_path),
		"checkpoint_epoch": epoch,
		"checkpoint_best_val_loss": best_val_loss,
		"trainable_parameters": count_parameters(model),
		"video_count": len(dataset),
		"ground_truth_segment_count": sum(len(value) for value in ground_truth.values()),
		"prediction_count": sum(len(value) for value in predictions_by_video.values()),
		"validation_losses": average_losses,
		"boundary_threshold": args.boundary_threshold,
		"max_boundary_candidates": args.max_boundary_candidates,
		"max_proposals_per_video": args.max_proposals,
		"nms_iou": args.nms_iou,
		"positive_weight_used_for_validation_loss": args.positive_weight,
		"dataset_statistics": dataset_stats,
		"boundary_probability_statistics": probability_summary,
		"class_agnostic_temporal_metrics": {},
	}

	ground_truth_boundary_coordinates = {}
	for video_id, segments_seconds in ground_truth.items():
		# Retrieve duration from the corresponding dataset sample.
		# dataset is ordered and keyed by video_id.
		pass
	video_duration_by_id = {sample["video_id"]: float(sample["duration"]) for sample in dataset.samples}
	for video_id, segments_seconds in ground_truth.items():
		duration = video_duration_by_id[video_id]
		ground_truth_boundary_coordinates[video_id] = [
			[start / duration * BOUNDARY_SCALE, end / duration * BOUNDARY_SCALE]
			for start, end in segments_seconds
		]
	metrics["boundary_level_metrics"] = boundary_level_metrics(
		predicted_boundaries, ground_truth_boundary_coordinates, args.boundary_tolerances
	)

	for threshold in (0.50, 0.75, 0.95):
		ap, prediction_count = average_precision_for_threshold(
			predictions_by_video, ground_truth, threshold
		)
		metrics["class_agnostic_temporal_metrics"][f"AP@tIoU{threshold:.2f}"] = ap
		for k in args.top_k_recall:
			recall = recall_at_k(predictions_by_video, ground_truth, k, threshold)
			metrics["class_agnostic_temporal_metrics"][f"Recall@{k}_tIoU{threshold:.2f}"] = recall

	print("\n========== VALIDATION ANALYSIS ==========")
	print(f"Validation loss: total={average_losses['total']:.6f} | boundary={average_losses['boundary']:.6f} | offset={average_losses['offset']:.6f}")
	print(f"Ground-truth segments: {metrics['ground_truth_segment_count']:,}")
	print(f"Generated proposals: {metrics['prediction_count']:,}")
	print("Boundary probability means (GT-positive / background):")
	for boundary_name in ("start", "end"):
		stats = probability_summary[boundary_name]
		pos_mean = stats["gt_positive"].get("mean", float("nan"))
		neg_mean = stats["background"].get("mean", float("nan"))
		print(f"  {boundary_name}: {pos_mean:.4f} / {neg_mean:.4f}")
	print("Boundary-level precision / recall / F1 (one-to-one point matching):")
	for tolerance, result in metrics["boundary_level_metrics"].items():
		print(f"  {tolerance}: start P/R/F1={result['start']['precision']:.3f}/{result['start']['recall']:.3f}/{result['start']['f1']:.3f}; "
			f"end P/R/F1={result['end']['precision']:.3f}/{result['end']['recall']:.3f}/{result['end']['f1']:.3f}")
	print("Class-agnostic temporal AP (not ActivityNet official class mAP):")
	for threshold in (0.50, 0.75, 0.95):
		key = f"AP@tIoU{threshold:.2f}"
		print(f"  {key}: {metrics['class_agnostic_temporal_metrics'][key]:.4f}")
	print("Recall@K:")
	for k in args.top_k_recall:
		values = [
			metrics["class_agnostic_temporal_metrics"][f"Recall@{k}_tIoU{threshold:.2f}"]
			for threshold in (0.50, 0.75, 0.95)
		]
		print(f"  Recall@{k}: tIoU .50={values[0]:.4f}, .75={values[1]:.4f}, .95={values[2]:.4f}")

	write_outputs(output_dir, predictions_by_video, metrics, args)

	dataset_stats_path = output_dir / "dataset_statistics.json"
	with dataset_stats_path.open("w", encoding="utf-8") as file:
		json.dump(dataset_stats, file, indent=2)
	print(f"[Saved] {dataset_stats_path}")

	histogram_path = output_dir / "boundary_probability_histograms.csv"
	write_probability_histograms(histogram_path, histogram_rows)
	print(f"[Saved] {histogram_path}")

	diagnostics_path = output_dir / "video_diagnostics.json"
	with diagnostics_path.open("w", encoding="utf-8") as file:
		json.dump(video_diagnostics[:max(args.sample_videos, 0)], file, indent=2)
	print(f"[Saved] {diagnostics_path} (first {max(args.sample_videos, 0)} videos)")


if __name__ == "__main__":
	main()

