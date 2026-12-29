"""A small causal byte latent transformer with block-level routing."""
from dataclasses import dataclass, replace
import math
import threading

import torch
from torch import nn

from ..inference.decoding import ByteSelector
from .blocks import GlobalBlock, LocalDecoderAttention
from .advice import apply_advice
from ..config_validation import validate_config
from ..patching.dynamic_chunking import DynamicChunker
from ..patching.patching import patch_ends
from .routing import quota_routes
from .routing_model import RoutingMixin
from .dna import connect_dna


@dataclass(frozen=True)
class Config:
    width: int = 32
    heads: int = 4
    patch_size: int = 4
    patching: str = "fixed"
    entropy_threshold: float = 1.5
    predictive_threshold: float = 3.5
    predictive_rule: str = "global"
    relative_threshold: float = 0.5
    min_patch_size: int = 2
    patch_boundary: str = "bytes"
    predictor_spec: dict | None = None
    max_blocks: int = 40
    optional_limit: int = 1
    route_threshold: float = 0.5
    router_quota: int = 0
    hash_buckets: int = 128
    memory: str = "hash"
    saturation: int = 32
    decay: float = 0.08
    removal_threshold: float = 0.015
    patch_positions: bool = False
    route_groups: int | None = None
    decoder_window: int = 0
    dna_count: int = 1
    dna_order: str = "fixed"
    dna_segments: tuple[tuple[int, str], ...] = ()
    stage_routing: bool = False
    growth_experts: tuple[str, ...] = ()
    cell_split_mask: tuple[int, ...] = ()
    cell_diffusion: float = 0.0
    block_quantization: str = "none"
    block_activation_bits: int = 0
    block_recurrence: str = "none"
    block_state_size: int = 4
    kv_heads: int | None = None
    layer_loop_start: int = 2
    layer_loop_layers: int = 3
    layer_loop_count: int = 1
    routing_balance_rate: float = 0.0
    shared_basis_rank: int = 0
    dynamic_target_bytes: float = 5.0
    adaptive_loop_target: float = 0.0


@dataclass
class Output:
    logits: torch.Tensor
    uses: dict[str, int]
    patches: int
    memory: list[dict]
    dna_routes: tuple[int, ...] = ()
    loop_logits: tuple[torch.Tensor, ...] = ()
    aux_loss: torch.Tensor | None = None
    mean_loop_depth: float = 1.0


class BLT(RoutingMixin, nn.Module):
    def __init__(self, sequence, config=Config()):
        super().__init__()
        validated = validate_config(sequence, config)
        self.config = config
        self.diagnostics = None
        table_mode = config.patching == "predicted" and config.predictor_spec is None
        self.register_buffer("predictive_entropy", torch.zeros(65536) if table_mode else None)
        self.register_buffer("first_entropy", torch.zeros(256) if table_mode else None)
        fork_mode = table_mode and config.predictive_rule == "global_fork"
        self.register_buffer("predictive_fork", torch.zeros(65536) if fork_mode else None)
        self.register_buffer("first_fork", torch.zeros(256) if fork_mode else None)
        self.register_buffer("predictive_ready", torch.tensor(False) if config.patching == "predicted" else None)
        self.sequence = sequence
        self.layout = validated.layout
        self.dna_stages = validated.dna_stages
        self.dna_segments = validated.dna_segments
        self.cell_inherited = validated.cell_inherited
        groups = config.route_groups
        self.patch_position_gain = nn.Parameter(torch.zeros(())) if config.patch_positions else None
        self.embedding = nn.Embedding(256, config.width)
        self.encoder = nn.Conv1d(config.width, config.width, 3, padding=2)
        self.chunker = (DynamicChunker(config.width, config.dynamic_target_bytes)
                        if config.patching == "dynamic" else None)
        self.loop_gate = None
        if config.adaptive_loop_target > 0:
            self.loop_gate = nn.Linear(config.width, 1)
            target_continue = min(0.95, max(0.05, (config.adaptive_loop_target - 1.0)
                                            / max(1, config.layer_loop_count - 1)))
            nn.init.normal_(self.loop_gate.weight, mean=0.0, std=0.1)
            nn.init.constant_(self.loop_gate.bias, torch.logit(torch.tensor(target_continue)).item())
        self.hash_tables = nn.ModuleDict({
            str(size): nn.Embedding(config.hash_buckets, config.width)
            for size in range(3, 9) if config.memory in {"hash", "both"}
        })
        self.blocks = nn.ModuleDict()
        self.routers = nn.ModuleDict()
        self.advice = nn.ModuleDict()
        self.stage_bases = nn.ModuleDict()
        self._block_basis_key = {}
        growth_set = set(config.growth_experts)
        for stage_index, stage in enumerate(self.layout.stages):
            optional_in_stage = [spec for spec in stage if spec.optional and spec.id not in growth_set]
            use_shared_basis = config.shared_basis_rank > 0 and len(optional_in_stage) > 1
            basis_key = f"stage_{stage_index}" if use_shared_basis else None
            if use_shared_basis:
                basis = nn.Linear(config.width, config.shared_basis_rank, bias=False)
                nn.init.orthogonal_(basis.weight)
                self.stage_bases[basis_key] = basis
            for spec in stage:
                block_basis_rank = config.shared_basis_rank if (use_shared_basis and spec.optional and spec.id not in growth_set) else 0
                if block_basis_rank > 0:
                    self._block_basis_key[spec.id] = basis_key
                if spec.weight not in self.blocks:
                    modern_block = config.stage_routing or config.shared_basis_rank > 0
                    self.blocks[spec.weight] = GlobalBlock(
                        config.width, config.heads, spec.kind, config.block_quantization,
                        config.block_activation_bits, config.block_recurrence, config.block_state_size,
                        config.kv_heads, shared_basis_rank=block_basis_rank,
                        use_swiglu=modern_block,
                        layer_scale_init=0.25 if modern_block else 0.0)
                if spec.optional:
                    self.routers[spec.id] = nn.Linear(config.width, 1)
                    nn.init.constant_(self.routers[spec.id].bias, 0.5)
                if config.memory in {"temporary", "both"}:
                    self.advice[spec.id] = nn.Linear(config.width, 1)
        self.decoder = nn.MultiheadAttention(config.width, config.heads, batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(config.width), nn.Linear(config.width, 256))
        self.group_router = nn.Linear(config.width, groups) if groups and groups > 1 else None
        self.local_decoder = None
        self.enable_decoder_window(config.decoder_window)
        self.dna_growth_gains = nn.ParameterDict()
        self.expert_gains = nn.ParameterDict({
            name: nn.Parameter(torch.zeros(())) for name in config.growth_experts
        })
        self.dna_growth_blocks = {}
        if config.dna_segments:
            core_size = self.dna_segments[0][0]
            active_start = config.dna_count - self.dna_segments[-1][0]
            for index in range(core_size, config.dna_count):
                self.dna_growth_gains[str(index)] = nn.Parameter(torch.zeros(()))
            self.requires_grad_(False)
            for index in range(core_size, config.dna_count):
                key = str(index)
                for spec in (spec for stage in self.dna_stages[index] for spec in stage):
                    self.dna_growth_blocks[spec.id] = key
                    if index >= active_start:
                        self.blocks[spec.weight].requires_grad_(True)
                        if spec.id in self.routers:
                            self.routers[spec.id].requires_grad_(True)
                        if spec.id in self.advice:
                            self.advice[spec.id].requires_grad_(True)
                if index >= active_start:
                    self.dna_growth_gains[key].requires_grad_(True)
        self.entropy_predictor = None
        if config.predictor_spec is not None:
            from ..patching.entropy_predictors import NeuralEntropyPredictor, PredictorSpec
            self.entropy_predictor = NeuralEntropyPredictor(PredictorSpec(**config.predictor_spec))
            self.entropy_predictor.requires_grad_(False)
        self._routing_bias_names = {}
        self._stage_route_counts = {}
        self._route_count_lock = threading.Lock()
        self._thread_state = threading.local()
        if config.stage_routing and config.routing_balance_rate > 0:
            growth_set = set(config.growth_experts)
            for stage_index, stage in enumerate(self.layout.stages):
                optional = sorted(
                    (spec for spec in stage if spec.optional and spec.id not in growth_set),
                    key=lambda spec: spec.id,
                )
                if len(optional) > 1:
                    stage_key = tuple(spec.id for spec in optional)
                    buffer_name = f"routing_bias_{stage_index}"
                    self.register_buffer(buffer_name, torch.zeros(len(optional)))
                    self._routing_bias_names[stage_key] = buffer_name

    @torch.no_grad()
    def update_routing_biases(self):
        rate = self.config.routing_balance_rate
        if rate <= 0 or not self._stage_route_counts:
            return
        for stage_key, counts in self._stage_route_counts.items():
            if counts.sum().item() <= 0:
                continue
            bias = getattr(self, self._routing_bias_names[stage_key])
            error = counts.to(bias.device, dtype=bias.dtype)
            error = error.mean() - error
            bias.add_(error.sign(), alpha=rate)
            bias.sub_(bias.mean())
            bias.clamp_(-0.35, 0.35)
        self._stage_route_counts.clear()

    def enable_decoder_window(self, window):
        if window < 0:
            raise ValueError("decoder window must be nonnegative")
        if self.local_decoder is not None:
            if window != self.config.decoder_window:
                raise ValueError("cannot change a trained decoder window")
            return ()
        if not window:
            return ()
        self.local_decoder = LocalDecoderAttention(self.config.width, self.config.heads, window)
        self.local_decoder.to(self.embedding.weight)
        self.config = replace(self.config, decoder_window=window)
        return tuple(self.local_decoder.parameters())

    def expand_hash_tables(self, buckets):
        current = self.config.hash_buckets
        if buckets == current:
            return {}
        if not self.hash_tables or buckets < current or buckets % current:
            raise ValueError("hash bucket expansion requires hash memory and a multiple of its current size")
        # When the new modulus is a multiple of the old one, each new bucket
        # starts with the exact embedding that its byte windows used previously.
        repeats = buckets // current
        expanded = nn.ModuleDict({
            size: nn.Embedding.from_pretrained(table.weight.detach().repeat(repeats, 1),
                                              freeze=not table.weight.requires_grad)
            for size, table in self.hash_tables.items()
        })
        parameters = {table.weight: expanded[size].weight
                      for size, table in self.hash_tables.items()}
        self.hash_tables = expanded
        self.config = replace(self.config, hash_buckets=buckets)
        return parameters

    def encode_batch(self, tokens):
        local = self.embedding(tokens)
        seq_len = tokens.size(1)
        for length, table in self.hash_tables.items():
            size = int(length)
            if seq_len < size:
                continue
            windows = tokens.unfold(1, size, 1)
            hashes = torch.zeros_like(windows[:, :, 0])
            for column in windows.unbind(2):
                hashes = (257 * hashes + column + 1) % self.config.hash_buckets
            hashed = table(hashes)
            if tokens.device.type == "privateuseone":
                prefix_pad = hashed.new_zeros(tokens.size(0), size - 1, hashed.size(2))
                local = local + torch.cat((prefix_pad, hashed), dim=1)
            else:
                local = local + nn.functional.pad(hashed, (0, 0, size - 1, 0))
        if tokens.device.type == "privateuseone":
            pad = self.encoder.padding[0]
            local_t = local.transpose(1, 2).contiguous()
            if pad:
                local_t = torch.cat((local_t.new_zeros(local_t.size(0), local_t.size(1), pad), local_t), dim=2)
            encoded = nn.functional.conv1d(
                local_t,
                self.encoder.weight,
                self.encoder.bias,
                stride=self.encoder.stride,
                padding=0,
                dilation=self.encoder.dilation,
                groups=self.encoder.groups,
            )
            return nn.functional.gelu(encoded.transpose(1, 2).contiguous())
        return nn.functional.gelu(self.encoder(local.transpose(1, 2))[:, :, :seq_len].transpose(1, 2))

    def encode(self, row):
        return self.encode_batch(row.unsqueeze(0)).squeeze(0)

    def forward(self, tokens, lengths=None):
        if self.predictive_ready is not None and not self.predictive_ready.item():
            raise RuntimeError("Fit predictive patching on training data before using the model")
        if tokens.ndim != 2 or tokens.dtype != torch.long or not all(tokens.shape):
            raise ValueError("tokens must be a nonempty [batch, bytes] LongTensor")
        bsz, max_len = tokens.shape
        sizes = [max_len] * bsz if lengths is None else list(lengths)
        if len(sizes) != bsz or any(not 1 <= size <= max_len for size in sizes):
            raise ValueError("invalid row lengths")
        uses = {spec.id: 0 for stage in self.layout.stages for spec in stage}
        memories, loop_rows, aux_losses, loop_depths = [], [], [], []
        patches = 0
        route_counts = [0] * self.config.dna_count

        # 1. Vectorized byte encoding for the entire batch in one GPU pass.
        local_batch = self.encode_batch(tokens)

        # 2. Vectorized dynamic chunking if enabled (single GPU->CPU sync).
        batch_ends = None
        batch_chunk_probs = None
        if self.chunker is not None:
            batch_ends, batch_chunk_probs, chunk_loss = self.chunker.forward_batch(
                local_batch, sizes, self.config.min_patch_size, self.config.patch_size
            )
            aux_losses.append(chunk_loss)

        if self.training and len(self.stage_bases) > 0:
            ortho_terms = []
            for basis in self.stage_bases.values():
                w = basis.weight
                gram = w @ w.T
                eye = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
                ortho_terms.append((gram - eye).square().mean())
            aux_losses.append(0.2 * torch.stack(ortho_terms).mean())

        need_values = (
            self.chunker is None
            or bool(self.advice)
            or self.diagnostics is not None
            or any(order == "variable" and count > 1 for count, order in self.dna_segments)
        )
        rows_cpu = tokens.detach().to("cpu").tolist() if need_values else None

        can_batch_route = (
            bsz > 1
            and self.config.dna_count == 1
            and self.config.route_groups is None
            and not self.config.router_quota
            and not self.cell_inherited
            and not self.config.growth_experts
            and not self.advice
            and self.local_decoder is None
            and self.diagnostics is None
            and (self.config.stage_routing
                 or all(len(stage) == 1 and not stage[0].optional for stage in self.dna_stages[0]))
        )

        if can_batch_route:
            ends_list = []
            patch_states_rows = []
            patch_lengths_rows = []
            for row_idx, size in enumerate(sizes):
                local = local_batch[row_idx, :size]
                if batch_ends is not None:
                    ends = batch_ends[row_idx]
                else:
                    values = bytes(rows_cpu[row_idx][:size])
                    row = tokens[row_idx, :size]
                    ends = patch_ends(values, self.config,
                                      self.predictive_entropy.detach().cpu().numpy() if self.predictive_entropy is not None else None,
                                      self.first_entropy.detach().cpu().numpy() if self.first_entropy is not None else None,
                                      self.entropy_predictor.next_entropies(row).cpu().numpy()
                                      if self.entropy_predictor is not None else None,
                                      self.predictive_fork.detach().cpu().numpy()
                                      if self.predictive_fork is not None else None,
                                      self.first_fork.detach().cpu().numpy()
                                      if self.first_fork is not None else None)
                ends_list.append(ends)
                starts = [0] + [end + 1 for end in ends[:-1]]
                states = (torch.stack([local[start:end + 1].mean(dim=0)
                                       for start, end in zip(starts, ends)])
                          if ends else local[:0])
                if batch_chunk_probs is not None and ends and self.training:
                    end_indices = tokens.new_tensor(ends)
                    gate = batch_chunk_probs[row_idx].index_select(0, end_indices)
                    states = states * (1.0 + (gate - gate.detach()))[:, None]
                if self.patch_position_gain is not None and ends:
                    channels = torch.arange(self.config.width, device=tokens.device)
                    frequencies = 10000 ** (-2 * (channels // 2) / self.config.width)
                    angles = torch.arange(len(ends), device=tokens.device)[:, None] * frequencies
                    encoding = torch.where(channels % 2 == 0, angles.sin(), angles.cos())
                    states = states + self.patch_position_gain * encoding.to(states.dtype)
                patch_states_rows.append(states)
                patch_lengths_rows.append([end - start + 1 for start, end in zip(starts, ends)])
                patches += len(ends)
                route_counts[0] += len(ends)

            max_patches = max((len(e) for e in ends_list), default=0)
            states_b = local_batch.new_zeros(bsz, max_patches, self.config.width)
            valid_mask = torch.zeros(bsz, max_patches, dtype=torch.bool, device=tokens.device)
            lengths_b = torch.zeros(bsz, max_patches, dtype=torch.long, device=tokens.device)
            for row_idx, (st, pl) in enumerate(zip(patch_states_rows, patch_lengths_rows)):
                if pl:
                    n_p = len(pl)
                    states_b[row_idx, :n_p] = st
                    valid_mask[row_idx, :n_p] = True
                    lengths_b[row_idx, :n_p] = tokens.new_tensor(pl)

            states_b, loop_states_b = self.route_unit_batched(
                states_b, valid_mask, lengths_b, uses, self.dna_stages[0]
            )
            loop_aux = getattr(self._thread_state, "loop_aux_loss", None)
            if loop_aux is not None:
                aux_losses.append(loop_aux)
                self._thread_state.loop_aux_loss = None
            route_aux = getattr(self._thread_state, "route_aux_loss", None)
            if route_aux is not None:
                aux_losses.append(route_aux)
                self._thread_state.route_aux_loss = None
            loop_depths.append(float(getattr(self._thread_state, "mean_loop_depth", 1.0)))

            positions = torch.arange(max_len, device=tokens.device)
            mask = torch.ones(bsz, max_len, max_patches + 1, dtype=torch.bool, device=tokens.device)
            mask[:, :, 0] = False
            for row_idx, ends in enumerate(ends_list):
                if ends:
                    n_p = len(ends)
                    end_t = tokens.new_tensor(ends)
                    mask[row_idx, :, 1:1 + n_p] = positions[:, None] < end_t[None, :]
            attn_mask = mask.repeat_interleave(self.config.heads, dim=0)
            sentinel = local_batch.new_zeros(bsz, 1, self.config.width)
            valid_pos = (positions[None, :] < tokens.new_tensor(sizes)[:, None]).unsqueeze(-1)

            def decode_batched(patch_tensor):
                ctx = torch.cat((sentinel, patch_tensor), dim=1)
                dec, _ = self.decoder(local_batch, ctx, ctx, attn_mask=attn_mask, need_weights=False)
                out = self.output(local_batch + dec)
                if any(size < max_len for size in sizes):
                    out = out * valid_pos.to(out.dtype)
                return out

            logits_batch = decode_batched(states_b)
            loop_logits = (
                tuple(decode_batched(ls) for ls in loop_states_b[:-1]) + (logits_batch,)
                if loop_states_b else ()
            )
            aux_loss = torch.stack(aux_losses).mean() if aux_losses else None
            mean_depth = sum(loop_depths) / len(loop_depths) if loop_depths else 1.0
            return Output(logits_batch, uses, patches, memories, tuple(route_counts),
                          loop_logits, aux_loss, mean_depth)

        routed_states_list = []
        ends_list = []
        executions_list = []
        values_list = []
        has_loop_outputs = False

        for row_idx, size in enumerate(sizes):
            local = local_batch[row_idx, :size]
            values = bytes(rows_cpu[row_idx][:size]) if rows_cpu is not None else b""
            values_list.append(values)
            if batch_ends is not None:
                ends = batch_ends[row_idx]
            else:
                row = tokens[row_idx, :size]
                ends = patch_ends(values, self.config,
                                  self.predictive_entropy.detach().cpu().numpy() if self.predictive_entropy is not None else None,
                                  self.first_entropy.detach().cpu().numpy() if self.first_entropy is not None else None,
                                  self.entropy_predictor.next_entropies(row).cpu().numpy()
                                  if self.entropy_predictor is not None else None,
                                  self.predictive_fork.detach().cpu().numpy()
                                  if self.predictive_fork is not None else None,
                                  self.first_fork.detach().cpu().numpy()
                                  if self.first_fork is not None else None)
            if self.diagnostics is not None:
                self.diagnostics.patches(values, ends, self)
            ends_list.append(ends)
            starts = [0] + [end + 1 for end in ends[:-1]]
            states = (torch.stack([local[start:end + 1].mean(dim=0)
                                   for start, end in zip(starts, ends)])
                      if ends else local[:0])
            if batch_chunk_probs is not None and ends and self.training:
                end_indices = tokens.new_tensor(ends)
                gate = batch_chunk_probs[row_idx].index_select(0, end_indices)
                states = states * (1.0 + (gate - gate.detach()))[:, None]
            if self.patch_position_gain is not None and ends:
                channels = torch.arange(self.config.width, device=tokens.device)
                frequencies = 10000 ** (-2 * (channels // 2) / self.config.width)
                angles = torch.arange(len(ends), device=tokens.device)[:, None] * frequencies
                encoding = torch.where(channels % 2 == 0, angles.sin(), angles.cos())
                states = states + self.patch_position_gain * encoding.to(states.dtype)
            patch_lengths = tokens.new_tensor([end - start + 1 for start, end in zip(starts, ends)])
            execution = {}
            dna_start = 0
            loop_states = ()
            for count, order in self.dna_segments:
                offsets = None
                if order == "variable" and count > 1:
                    offsets = tokens.new_tensor([sum(values[start:end + 1]) % count
                                                 for start, end in zip(starts, ends)])
                    counts = offsets.bincount(minlength=count).tolist()
                else:
                    counts = [len(ends)] + [0] * (count - 1)
                for index, added in enumerate(counts, dna_start):
                    route_counts[index] += added
                states, masks, loop_states = self.route_segment(states, patch_lengths, uses, offsets,
                                                                 dna_start, count, order)
                loop_aux = getattr(self._thread_state, "loop_aux_loss", None)
                if loop_aux is not None:
                    aux_losses.append(loop_aux)
                    self._thread_state.loop_aux_loss = None
                route_aux = getattr(self._thread_state, "route_aux_loss", None)
                if route_aux is not None:
                    aux_losses.append(route_aux)
                    self._thread_state.route_aux_loss = None
                loop_depths.append(float(getattr(self._thread_state, "mean_loop_depth", 1.0)))
                execution.update(masks)
                dna_start += count
            patches += len(ends)
            routed_states_list.append((states, loop_states))
            executions_list.append(execution)
            if loop_states:
                has_loop_outputs = True

        # 3. Fast batched decoder + output head when no per-row advice/loop_states/local_decoder.
        if not self.advice and self.local_decoder is None and not has_loop_outputs and self.diagnostics is None:
            max_patches = max((len(e) for e in ends_list), default=0)
            context = local_batch.new_zeros(bsz, max_patches + 1, self.config.width)
            positions = torch.arange(max_len, device=tokens.device)
            # attn_mask: [B, L, max_patches + 1], True = blocked
            mask = torch.ones(bsz, max_len, max_patches + 1, dtype=torch.bool, device=tokens.device)
            mask[:, :, 0] = False  # Sentinel always visible
            for row_idx, (ends, (states, _)) in enumerate(zip(ends_list, routed_states_list)):
                if ends:
                    n_p = len(ends)
                    context[row_idx, 1:1 + n_p] = states
                    end_t = tokens.new_tensor(ends)
                    mask[row_idx, :, 1:1 + n_p] = positions[:, None] < end_t[None, :]
            attn_mask = mask.repeat_interleave(self.config.heads, dim=0)
            decoded, _ = self.decoder(local_batch, context, context, attn_mask=attn_mask, need_weights=False)
            logits_batch = self.output(local_batch + decoded)
            # Zero out padded tail positions for exact parity with per-row padding.
            if any(size < max_len for size in sizes):
                valid_mask = positions[None, :] < tokens.new_tensor(sizes)[:, None]
                logits_batch = logits_batch * valid_mask.unsqueeze(-1).to(logits_batch.dtype)
            aux_loss = torch.stack(aux_losses).mean() if aux_losses else None
            mean_depth = sum(loop_depths) / len(loop_depths) if loop_depths else 1.0
            return Output(logits_batch, uses, patches, memories, tuple(route_counts), (), aux_loss, mean_depth)

        # Fallback per-row decoder for advice / local_decoder / multi-path loop_states / diagnostics.
        outputs = []
        for row_idx, size in enumerate(sizes):
            local = local_batch[row_idx, :size]
            values = values_list[row_idx]
            ends = ends_list[row_idx]
            states, loop_states = routed_states_list[row_idx]
            execution = executions_list[row_idx]
            context = torch.cat((local.new_zeros(1, self.config.width), states)).unsqueeze(0)
            positions = torch.arange(size, device=tokens.device)
            mask = torch.cat((positions.new_zeros(size, 1, dtype=torch.bool),
                              positions[:, None] < tokens.new_tensor(ends)[None, :]), dim=1)
            row_loop_logits = []
            for loop_state in loop_states[:-1]:
                loop_context = torch.cat((local.new_zeros(1, self.config.width),
                                          loop_state)).unsqueeze(0)
                loop_decoded, _ = self.decoder(local.unsqueeze(0), loop_context, loop_context,
                                               attn_mask=mask, need_weights=False)
                loop_hidden = local + loop_decoded[0]
                if self.local_decoder is not None:
                    loop_hidden = self.local_decoder(loop_hidden)
                row_loop_logits.append(nn.functional.pad(self.output(loop_hidden),
                                                         (0, 0, 0, max_len - size)))
            decoded, _ = self.decoder(local.unsqueeze(0), context, context,
                                      attn_mask=mask, need_weights=False)
            hidden = local + decoded[0]
            if self.local_decoder is not None:
                hidden = self.local_decoder(hidden)
            logits = self.output(hidden)
            if self.advice:
                logits, stats = self.advise(values, ends, execution, hidden, logits)
                memories.append(stats)
            if self.diagnostics is not None:
                self.diagnostics.predictions(values, logits)
            outputs.append(nn.functional.pad(logits, (0, 0, 0, max_len - size)))
            if loop_states:
                row_loop_logits.append(outputs[-1])
            loop_rows.append(row_loop_logits)
        loop_logits = tuple(torch.stack([row[index] for row in loop_rows])
                            for index in range(self.config.layer_loop_count)) if loop_rows and loop_rows[0] else ()
        aux_loss = torch.stack(aux_losses).mean() if aux_losses else None
        mean_depth = sum(loop_depths) / len(loop_depths) if loop_depths else 1.0
        return Output(torch.stack(outputs), uses, patches, memories, tuple(route_counts),
                      loop_logits, aux_loss, mean_depth)

    def advise(self, values, ends, execution, hidden, logits):
        return apply_advice(self, values, ends, execution, hidden, logits)

    @torch.no_grad()
    def generate(self, prompt, count, *, options=None):
        if not prompt or count < 0:
            raise ValueError("generation requires a prompt and a nonnegative byte count")
        previous_mode = self.training
        self.eval()
        try:
            data = bytearray(prompt)
            selector = ByteSelector(prompt, options) if options is not None else None
            for remaining in range(count, 0, -1):
                row = self.embedding.weight.new_tensor(list(data), dtype=torch.long)[None]
                logits = self(row).logits[0, -1]
                data.append(selector.select(logits, remaining) if selector else logits.argmax().item())
            return bytes(data)
        finally:
            self.train(previous_mode)
