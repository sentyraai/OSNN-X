"""Cross-batch supervised contrastive memory with metadata-aware false-negative masking.

Only training examples should ever be passed to update(). The module deliberately
stores historical embeddings detached from autograd and persists both tensor and
identity metadata in its state_dict.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import nn
import torch.nn.functional as F


class CrossBatchMemoryBank(nn.Module):
    def __init__(self, capacity: int, embedding_dim: int, label_dim: int,
                 temperature: float = 0.10):
        super().__init__()
        if min(capacity, embedding_dim, label_dim) <= 0:
            raise ValueError("capacity, embedding_dim and label_dim must be positive")
        if not 0.0 < temperature <= 1.0:
            raise ValueError("temperature must be in (0, 1]")
        self.capacity = int(capacity)
        self.embedding_dim = int(embedding_dim)
        self.label_dim = int(label_dim)
        self.temperature = float(temperature)
        self.register_buffer("embeddings", torch.zeros(capacity, embedding_dim))
        self.register_buffer("targets", torch.zeros(capacity, label_dim))
        self.register_buffer("valid", torch.zeros(capacity, dtype=torch.bool))
        self.register_buffer("pointer", torch.zeros((), dtype=torch.long))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))
        self._sample_ids: list[str | None] = [None] * capacity
        self._source_ids: list[str | None] = [None] * capacity
        self._campaign_ids: list[str | None] = [None] * capacity

    def get_extra_state(self):
        return {
            "sample_ids": self._sample_ids,
            "source_ids": self._source_ids,
            "campaign_ids": self._campaign_ids,
        }

    def set_extra_state(self, state):
        state = state or {}
        for field in ("sample_ids", "source_ids", "campaign_ids"):
            values = list(state.get(field, [None] * self.capacity))
            if len(values) != self.capacity:
                raise ValueError(f"memory-bank {field} metadata has an incompatible length")
            setattr(self, "_" + field, values)

    def _metadata(self, values: Sequence[str] | None, size: int, name: str) -> list[str | None]:
        if values is None:
            return [None] * size
        if len(values) != size:
            raise ValueError(f"{name} metadata must have one value per embedding")
        return [None if value is None or value == "" else str(value) for value in values]

    @torch.no_grad()
    def update(self, embeddings: torch.Tensor, targets: torch.Tensor, *,
               sample_ids: Sequence[str] | None = None,
               source_ids: Sequence[str] | None = None,
               campaign_ids: Sequence[str] | None = None) -> None:
        if embeddings.ndim != 2 or embeddings.shape[1] != self.embedding_dim:
            raise ValueError("embeddings must have shape [batch, embedding_dim]")
        if targets.shape != (embeddings.shape[0], self.label_dim):
            raise ValueError("targets must have shape [batch, label_dim]")
        if not torch.isfinite(embeddings).all() or not torch.isfinite(targets).all():
            raise ValueError("memory-bank updates must be finite")
        if torch.any((targets < 0) | (targets > 1)):
            raise ValueError("targets must be in [0, 1]")
        size = embeddings.shape[0]
        ids = self._metadata(sample_ids, size, "sample_ids")
        sources = self._metadata(source_ids, size, "source_ids")
        campaigns = self._metadata(campaign_ids, size, "campaign_ids")
        vectors = F.normalize(embeddings.detach().float(), dim=-1).to(self.embeddings.device)
        labels = targets.detach().float().to(self.targets.device)
        # Keep the newest observation for a repeated identity in the incoming batch.
        last_position = {identity: index for index, identity in enumerate(ids) if identity is not None}
        keep = [index for index, identity in enumerate(ids)
                if identity is None or last_position[identity] == index]
        for index in keep:
            identity = ids[index]
            if identity is not None:
                # Replace an older copy already in memory instead of allowing repeated
                # epochs to fill the queue with multiple embeddings for one sample.
                for old_slot in torch.where(self.valid)[0].tolist():
                    if self._sample_ids[old_slot] == identity:
                        self.valid[old_slot] = False
                        self._sample_ids[old_slot] = None
                        self._source_ids[old_slot] = None
                        self._campaign_ids[old_slot] = None
                        self.count.sub_(1).clamp_(min=0)
            slot = int(self.pointer.item())
            was_valid = bool(self.valid[slot])
            self.embeddings[slot].copy_(vectors[index])
            self.targets[slot].copy_(labels[index])
            self.valid[slot] = True
            self._sample_ids[slot] = identity
            self._source_ids[slot] = sources[index]
            self._campaign_ids[slot] = campaigns[index]
            self.pointer.fill_((slot + 1) % self.capacity)
            if not was_valid:
                self.count.fill_(min(self.capacity, int(self.count.item()) + 1))

    @torch.no_grad()
    def update_distributed(self, embeddings: torch.Tensor, targets: torch.Tensor, *,
                            sample_ids: Sequence[str] | None = None,
                            source_ids: Sequence[str] | None = None,
                            campaign_ids: Sequence[str] | None = None) -> None:
        """Synchronize same-step training rows across initialized DDP ranks.

        Metadata is gathered alongside vectors so duplicate identities and same-source
        false negatives are treated consistently by every replica. Single-process use
        is identical to update().
        """
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            self.update(embeddings, targets, sample_ids=sample_ids,
                        source_ids=source_ids, campaign_ids=campaign_ids)
            return
        world_size = torch.distributed.get_world_size()
        payload = {
            "embeddings": embeddings.detach().float().cpu(),
            "targets": targets.detach().float().cpu(),
            "sample_ids": list(sample_ids) if sample_ids is not None else [None] * embeddings.shape[0],
            "source_ids": list(source_ids) if source_ids is not None else [None] * embeddings.shape[0],
            "campaign_ids": list(campaign_ids) if campaign_ids is not None else [None] * embeddings.shape[0],
        }
        gathered = [None for _ in range(world_size)]
        torch.distributed.all_gather_object(gathered, payload)
        vectors = torch.cat([item["embeddings"] for item in gathered], dim=0).to(self.embeddings.device)
        labels = torch.cat([item["targets"] for item in gathered], dim=0).to(self.targets.device)
        ids = sum((item["sample_ids"] for item in gathered), [])
        sources = sum((item["source_ids"] for item in gathered), [])
        campaigns = sum((item["campaign_ids"] for item in gathered), [])
        self.update(vectors, labels, sample_ids=ids, source_ids=sources, campaign_ids=campaigns)

    def _active(self):
        positions = torch.where(self.valid)[0]
        return (self.embeddings.index_select(0, positions),
                self.targets.index_select(0, positions), positions.tolist())

    def loss(self, anchors: torch.Tensor, targets: torch.Tensor, *,
             sample_ids: Sequence[str] | None = None,
             source_ids: Sequence[str] | None = None,
             campaign_ids: Sequence[str] | None = None) -> torch.Tensor:
        """Compute multi-label InfoNCE; same-source/campaign non-positives are ignored.

        Positive pairs are defined by overlapping labels. Candidates from the same
        sample, source, or campaign that do not overlap labels are masked rather
        than being treated as negatives. No hard-negative assumption is made for
        ambiguous or unknown samples.
        """
        if anchors.ndim != 2 or anchors.shape[1] != self.embedding_dim:
            raise ValueError("anchors must have shape [batch, embedding_dim]")
        if targets.shape != (anchors.shape[0], self.label_dim):
            raise ValueError("targets must have shape [batch, label_dim]")
        batch = anchors.shape[0]
        if batch == 0:
            return anchors.new_zeros(())
        ids = self._metadata(sample_ids, batch, "sample_ids")
        sources = self._metadata(source_ids, batch, "source_ids")
        campaigns = self._metadata(campaign_ids, batch, "campaign_ids")
        bank_e, bank_y, bank_slots = self._active()
        # Current batch candidates allow within-batch and across-batch positives.
        current = F.normalize(anchors.float(), dim=-1)
        candidate_vectors = torch.cat([current, bank_e.detach().to(current.device)], dim=0)
        candidate_targets = torch.cat([targets.float(), bank_y.detach().to(targets.device)], dim=0)
        similarities = current @ candidate_vectors.T / self.temperature
        candidate_count = candidate_vectors.shape[0]
        allowed = torch.ones((batch, candidate_count), dtype=torch.bool, device=anchors.device)
        # Exclude self-comparisons and duplicate identities.
        for i in range(batch):
            allowed[i, i] = False
            for j in range(batch):
                if i != j and ids[i] is not None and ids[i] == ids[j]:
                    allowed[i, j] = False
                elif i != j and sources[i] is not None and sources[i] == sources[j]:
                    # A known label overlap is still a positive; only non-overlap is masked below.
                    pass
            for bank_index, slot in enumerate(bank_slots):
                col = batch + bank_index
                if ids[i] is not None and ids[i] == self._sample_ids[slot]:
                    allowed[i, col] = False
        overlap = ((targets >= 0.5).float() @ (candidate_targets >= 0.5).float().T) > 0
        positive = overlap & allowed
        # Do not treat same-source or same-campaign non-overlapping samples as negatives.
        for i in range(batch):
            for j in range(batch):
                if i == j:
                    continue
                if ((sources[i] is not None and sources[i] == sources[j]) or
                    (campaigns[i] is not None and campaigns[i] == campaigns[j])) and not bool(overlap[i, j]):
                    allowed[i, j] = False
            for bank_index, slot in enumerate(bank_slots):
                col = batch + bank_index
                same_source = sources[i] is not None and sources[i] == self._source_ids[slot]
                same_campaign = campaigns[i] is not None and campaigns[i] == self._campaign_ids[slot]
                if (same_source or same_campaign) and not bool(overlap[i, col]):
                    allowed[i, col] = False
        positive = overlap & allowed
        allowed_logits = similarities.masked_fill(~allowed, torch.finfo(similarities.dtype).min)
        valid_anchors = positive.any(dim=1) & allowed.any(dim=1)
        if not bool(valid_anchors.any()):
            return anchors.new_zeros(())
        log_prob = similarities - torch.logsumexp(allowed_logits, dim=1, keepdim=True)
        pos_count = positive.sum(dim=1).clamp_min(1)
        per_anchor = -(log_prob.masked_fill(~positive, 0.0).sum(dim=1) / pos_count)
        return per_anchor[valid_anchors].mean().to(anchors.dtype)

    def extra_repr(self) -> str:
        return (f"capacity={self.capacity}, embedding_dim={self.embedding_dim}, "
                f"label_dim={self.label_dim}, count={int(self.count.item())}")
