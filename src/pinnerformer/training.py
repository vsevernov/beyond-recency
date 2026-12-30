"""Local training loop for the four objectives from the public experiment."""

import logging
import math
import random
import time
from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.data import DataLoader

from .datasets import Collators, PinnerFormerTrainDataset
from .diagnostics import EmbeddingDiagnostics, ValidationRanking
from .loss import LogQCorrection, sampled_softmax
from .multi_interest import supervised_anchors
from .optimization import make_optimizers

logger = logging.getLogger(__name__)

FEATURES = (
    "track_indices",
    "track_group_indices",
    "event_type_ids",
    "is_organic",
    "seq_mask",
    "timestamps",
    "time_since_previous",
)


def encode(model, batch, **kwargs):
    if "surface_indices" in batch:
        kwargs["surface_indices"] = batch["surface_indices"]
    if model.use_listen_duration:
        kwargs["listen_seconds"] = batch.get("listen_seconds")
    return model.get_users_embeddings(*(batch[key] for key in FEATURES), **kwargs)


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def bucket_loader(frame, model, args, cutoff, objective, seed, *, validation):
    dataset = PinnerFormerTrainDataset(
        frame,
        observed_until=cutoff - 1,
        max_seq_len=args.length,
        n_sample_positions=args.sample_positions,
        target_window_days=args.horizon_days,
        min_hist=args.min_history,
        mode=objective,
        target_window_positions=args.target_window_positions,
        mask_positives_cap=args.mask_positives_cap,
        max_labels=args.max_labels,
        daa_label_pool=args.daa_label_pool,
        deterministic=validation,
        sequences_per_user=1 if validation else args.sequences_per_user,
        allow_unsupervised=True,
    )
    collate = Collators().get_train_collator_fn(model.num_tracks, args.negatives, seed)
    return DataLoader(
        dataset,
        batch_size=args.validation_batch_size if validation else args.batch_size,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        shuffle=not validation,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
        drop_last=args.drop_last and not validation,
    )


def batch_loss(
    model, batch, args, step, logq, *, training, ranking=None, logq_stats=None
):
    batch = {key: value.to(args.device) for key, value in batch.items()}
    readout = {}
    if model.interest_mode != "off":
        limit = args.anchors_per_row if model.interest_mode == "query_tokens" else None
        anchors, valid = supervised_anchors(batch["targets_mask"], limit, step)
        rows = torch.arange(anchors.size(0), device=anchors.device)[:, None]
        batch["targets"] = batch["targets"][rows, anchors]
        mask = batch["targets_mask"][rows, anchors]
        batch["targets_mask"] = mask & (
            valid.unsqueeze(-1) if mask.ndim == 3 else valid
        )
        readout["anchors"] = anchors
    if training and logq is not None:
        logq.update(batch["targets"][batch["targets_mask"]])
    amp = (
        training
        and args.device == "cuda"
        and args.amp
        and torch.cuda.is_bf16_supported()
    )
    with torch.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext():
        loss = sampled_softmax(
            model,
            encode(model, batch, **readout),
            batch,
            step,
            logq=logq,
            inbatch_negatives=args.inbatch_negatives,
            mask_all_user_positives=args.mask_all_user_positives,
            ranking=ranking,
            logq_stats=logq_stats,
        )
    supervised = batch["targets_mask"].flatten(1).any(1)
    users = batch["user_index"].reshape(-1)[supervised].unique().numel()
    return loss, users


@torch.inference_mode()
def validate_bucket(
    model, frame, args, cutoff, objective, logq, ranking=None, *, seed=7
):
    model.eval()
    loader = bucket_loader(frame, model, args, cutoff, objective, seed, validation=True)
    total = count = 0
    for step, batch in enumerate(loader):
        kwargs = {"ranking": ranking} if ranking is not None else {}
        loss, users = batch_loss(
            model, batch, args, step, logq, training=False, **kwargs
        )
        total += loss.item() * users
        count += users
    return total / count if count else None


def validation_hitrate(model, shards, args, cutoff, objective, epoch, writer):
    # All held-out buckets see the same model snapshot. The loader fixes both
    # targets and negative draws, and the ranking accumulator uses raw scores.
    ranking = ValidationRanking()
    for part in sorted(shards.root.glob("bucket=*")):
        bucket = int(part.name.removeprefix("bucket="))
        frame = shards.read_validation(bucket)
        if frame.height:
            validate_bucket(
                model, frame, args, cutoff, objective, None, ranking, seed=7 + bucket
            )
    if not ranking.pairs:
        raise ValueError(
            "Checkpoint selection requires validation positives with eligible negatives"
        )
    score = ranking.values()["hitrate@10"]
    if writer is not None:
        writer.add_scalar("epoch_validation/hitrate@10", score, epoch)
        writer.add_scalar("epoch_validation_size/pairs", ranking.pairs, epoch)
    return score


def fit(
    model,
    shards,
    counts,
    args,
    cutoff,
    objective,
    *,
    dataset_name,
    writer=None,
    best_path=None,
):
    label = f"{dataset_name}/{objective}"
    logger.info(
        "[%s] Preparing training sequences (%d nonempty training buckets)",
        label,
        len(counts),
    )
    random.seed(args.seed)
    strength = args.lambda_logq if args.logq else 0.0
    logq = (
        LogQCorrection(
            model.num_tracks,
            strength,
            args.device,
            freq_estimator=args.freq_estimator,
            cms_table_size=args.cms_table_size,
            cms_n_hashes=args.cms_n_hashes,
        )
        if strength
        else None
    )
    logger.info(
        "[%s] Training on %s (logQ strength=%g, estimator=%s, optimizer=%s)",
        label,
        args.device,
        strength,
        args.freq_estimator,
        args.embedding_optimizer,
    )
    batches = sum(counts.values())
    if args.schedule_steps == "epoch-estimate":
        steps = max(1, (batches // args.grad_accum_steps) * args.epochs)
    else:
        steps = (
            sum(math.ceil(n / args.grad_accum_steps) for n in counts.values())
            * args.epochs
        )
    optimizers, schedules, trunk = make_optimizers(model, args, steps)
    logger.info(
        "[%s] Batch size=%d, accumulation=%d, LR schedule=%d steps, uniform negatives=%d, in-batch cap=%d",
        label,
        args.batch_size,
        args.grad_accum_steps,
        steps,
        args.negatives,
        args.inbatch_negatives,
    )
    losses = []
    if best_path is not None:
        initial_score = validation_hitrate(
            model, shards, args, cutoff, objective, 0, writer
        )
        logger.info(
            "[%s] Initial validation sampled HitRate@10=%.5f", label, initial_score
        )
        best_score = -math.inf
        best_epoch = 0
    global_step = 0
    diagnostics = EmbeddingDiagnostics(model) if writer is not None else None
    if diagnostics is not None:
        diagnostics.record(writer, model, global_step)
    for epoch in range(args.epochs):
        started = time.perf_counter()
        total = count = seen = 0
        logger.info(
            "[%s] Epoch %d/%d started (%d batches)",
            label,
            epoch + 1,
            args.epochs,
            batches,
        )
        order = shards.epoch_order(args.bucket_seed, epoch)
        for position, bucket in enumerate(order):
            if not counts.get(bucket):
                continue
            loader = bucket_loader(
                shards.read_train(bucket, epoch=epoch),
                model,
                args,
                cutoff,
                objective,
                args.seed + epoch * 1000 + position,
                validation=False,
            )
            logger.info(
                "[%s] Bucket %d/%d (id=%d, eligible users=%d/%d, batches=%d)",
                label,
                position + 1,
                len(order),
                bucket,
                loader.dataset.n_with_cutoff,
                len(loader.dataset.users_ids),
                len(loader),
            )
            model.train()
            for i, batch in enumerate(loader):
                offset = i % args.grad_accum_steps
                group_size = min(args.grad_accum_steps, len(loader) - i + offset)
                if offset == 0:
                    for optimizer in optimizers:
                        optimizer.zero_grad(set_to_none=True)
                report_batch = writer is not None and (
                    i % 10 == 0 or i + 1 == len(loader)
                )
                logq_stats = {} if report_batch and logq is not None else None
                loss, users = batch_loss(
                    model,
                    batch,
                    args,
                    global_step,
                    logq,
                    training=True,
                    logq_stats=logq_stats,
                )
                (loss / group_size).backward()
                if offset + 1 == group_size:
                    if writer is not None:
                        writer.add_scalar(
                            "lr/encoder",
                            optimizers[0].param_groups[0]["lr"],
                            global_step + 1,
                        )
                        writer.add_scalar(
                            "lr/embeddings",
                            optimizers[1].param_groups[0]["lr"],
                            global_step + 1,
                        )
                    if args.grad_clip:
                        torch.nn.utils.clip_grad_norm_(trunk, args.grad_clip)
                    for optimizer in optimizers:
                        optimizer.step()
                    if global_step < steps:
                        for schedule in schedules:
                            schedule.step()
                    global_step += 1
                    if diagnostics is not None and (
                        global_step % 10 == 0 or i + 1 == len(loader)
                    ):
                        diagnostics.record(writer, model, global_step)
                seen += 1
                batch_value = loss.item()
                total += users * batch_value
                count += users
                if report_batch:
                    batch_step = epoch * batches + seen
                    writer.add_scalar(
                        "progress/percent",
                        100 * batch_step / (batches * args.epochs),
                        batch_step,
                    )
                    if logq_stats:
                        for name, value in logq_stats.items():
                            writer.add_scalar(name, value, batch_step)
                    if users:
                        writer.add_scalar("Loss Train/train", batch_value, batch_step)
                    if count:
                        writer.add_scalar(
                            "Loss Train/running", total / count, batch_step
                        )
                if i % 10 == 0:
                    logger.info(
                        "[%s] Epoch %d/%d batch %d/%d bucket=%d step=%d running_loss=%.5f",
                        label,
                        epoch + 1,
                        args.epochs,
                        seen,
                        batches,
                        bucket,
                        global_step,
                        total / count if count else float("nan"),
                    )
            del loader
            validation = shards.read_validation(bucket)
            if validation.height:
                ranking = ValidationRanking() if writer is not None else None
                val_loss = validate_bucket(
                    model, validation, args, cutoff, objective, logq, ranking
                )
                if writer is not None and val_loss is not None:
                    writer.add_scalar("Loss Val/val", val_loss, global_step)
                    for metric, value in ranking.values().items():
                        writer.add_scalar(f"metric/{metric}/val", value, global_step)
                    if ranking.pairs:
                        writer.add_scalar(
                            "validation/pairs", ranking.pairs, global_step
                        )
                logger.info(
                    "[%s] Bucket %d validation loss=%s",
                    label,
                    bucket,
                    "n/a" if val_loss is None else f"{val_loss:.5f}",
                )
            del validation
        if not count or not math.isfinite(total):
            raise ValueError(
                f"No finite supervised training loss for {objective}. Check history and target windows."
            )
        losses.append(total / count)
        if best_path is not None:
            score = validation_hitrate(
                model, shards, args, cutoff, objective, epoch + 1, writer
            )
            if score > best_score:
                best_score, best_epoch = score, epoch + 1
                torch.save(model.state_dict(), best_path)
            if writer is not None:
                writer.add_scalar("checkpoint/best_epoch", best_epoch, epoch + 1)
            logger.info(
                "[%s] Epoch %d validation sampled HitRate@10=%.5f (best %.5f at epoch %d)",
                label,
                epoch + 1,
                score,
                best_score,
                best_epoch,
            )
        if writer is not None:
            writer.add_scalar("loss/train_epoch", losses[-1], epoch + 1)
            writer.flush()
        logger.info(
            "[%s] Epoch %d/%d finished in %.1fs (loss=%.5f, supervised user examples=%d, step=%d)",
            label,
            epoch + 1,
            args.epochs,
            time.perf_counter() - started,
            losses[-1],
            count,
            global_step,
        )
    return losses
