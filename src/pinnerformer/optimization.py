"""Single-process optimizers for the encoder and trainable feature tables."""

import math

import torch
from torch import nn

from .hashed_embedding import HashedEmbedding


class RowWiseAdagrad(torch.optim.Optimizer):
    """Adagrad with one mean-square accumulator per embedding row."""

    def __init__(self, params, lr, eps):
        super().__init__(params, {"lr": lr, "eps": eps})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for weight in group["params"]:
                if weight.grad is None:
                    continue
                grad = weight.grad.coalesce()
                rows = grad.indices()[0]
                values = grad.values()
                state = self.state[weight]
                if "sum" not in state:
                    state["sum"] = weight.new_zeros(weight.shape[0])
                accum = state["sum"]
                accum.index_add_(0, rows, values.square().mean(dim=1))
                scale = accum[rows].sqrt().add_(group["eps"])
                weight.index_add_(0, rows, values / scale[:, None], alpha=-group["lr"])


def make_optimizers(model, args, steps):
    tables = [
        m.weight
        for m in model.modules()
        if isinstance(m, nn.Embedding) and m.sparse and m.weight.requires_grad
    ]
    table_ids = set(map(id, tables))
    no_decay = {id(model.log_temp), *map(id, model.ts_encoding.parameters())}
    for module in model.modules():
        if isinstance(module, (nn.Embedding, nn.LayerNorm)):
            no_decay.update(map(id, module.parameters(recurse=False)))
    groups = [[], []]
    for name, param in model.named_parameters():
        if param.requires_grad and id(param) not in table_ids:
            groups[int("bias" in name or id(param) in no_decay)].append(param)
    trunk = torch.optim.AdamW(
        [
            {"params": groups[0], "weight_decay": args.weight_decay},
            {"params": groups[1], "weight_decay": 0.0},
        ],
        lr=args.lr,
    )
    warmup = int(steps * args.warmup_fraction)

    def trunk_factor(step):
        if step < warmup:
            start = args.warmup_start_lr / args.lr
            return start + (1 - start) * step / max(1, warmup - 1)
        progress = min(1, (step - warmup) / (steps - warmup))
        floor = args.min_lr / args.lr
        return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2

    schedules = [torch.optim.lr_scheduler.LambdaLR(trunk, trunk_factor)]
    if args.embedding_optimizer == "sparse-adam":
        embedding = torch.optim.SparseAdam(tables, lr=args.lr)
        schedules.append(torch.optim.lr_scheduler.LambdaLR(embedding, trunk_factor))
    else:
        embedding = RowWiseAdagrad(tables, args.embedding_lr, args.embedding_eps)
        schedules.append(
            torch.optim.lr_scheduler.LinearLR(
                embedding,
                start_factor=max(1e-4, args.embedding_warmup_factor),
                total_iters=max(1, warmup),
            )
        )
    hashed = {
        id(p)
        for m in model.modules()
        if isinstance(m, HashedEmbedding)
        for p in m.parameters()
    }
    clip_params = [p for group in groups for p in group if id(p) not in hashed]
    return [trunk, embedding], schedules, clip_params
