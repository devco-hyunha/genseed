"""Routing execution for BLT stages and DNA segments."""
import torch

from .routing import quota_routes


class RoutingMixin:
    @staticmethod
    def _rms_norm_states(states):
        return states / states.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()

    def _router_scores(self, specs, states, cap: float = 4.0):
        # Spherical (S^{d-1}) cosine routing: both states and router weights are unit-normalized
        # so logits stay geometrically bounded in [-cap, +cap] without vanishing sigmoid gradients.
        unit_states = torch.nn.functional.normalize(states, dim=-1, eps=1e-6)
        unit_weights = []
        logits_list = []
        for spec in specs:
            router = self.routers[spec.id]
            unit_w = torch.nn.functional.normalize(router.weight, dim=-1, eps=1e-6)
            unit_weights.append(unit_w)
            cos_sim = torch.nn.functional.linear(unit_states, unit_w).squeeze(-1)
            bias = router.bias.clamp(-2.0, 2.0) if router.bias is not None else 0.0
            logit = cap * cos_sim + bias
            if cap > 0:
                logit = cap * torch.tanh(logit / cap)
            logits_list.append(logit)
        if self.training and self.config.routing_balance_rate > 0 and len(unit_weights) > 1:
            w_mat = torch.cat(unit_weights, dim=0)
            gram = w_mat @ w_mat.T
            eye = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
            ortho = (gram - eye).square().mean()
            lb_list = getattr(self._thread_state, "lb_losses", None)
            if lb_list is not None:
                lb_list.append(0.5 * ortho)
        return torch.stack(logits_list, dim=-1).sigmoid()

    def _loop_gate_probs(self, states, cap: float = 4.0):
        normed = self._rms_norm_states(states)
        logits = self.loop_gate(normed).squeeze(-1)
        if cap > 0:
            logits = cap * torch.tanh(logits / cap)
        return logits.sigmoid()

    def route_unit_once(self, states, lengths, uses, stages):
        remaining = torch.full_like(lengths, self.config.optional_limit)
        execution = {}
        cell_signal = torch.zeros_like(states) if self.cell_inherited and self.config.cell_diffusion else None
        groups = self.config.route_groups
        group_choices = group_gains = None
        if self.group_router is not None:
            probabilities = self.group_router(states).softmax(dim=-1)
            group_gains, group_choices = probabilities.max(dim=-1)
        for layer, stage in enumerate(stages):
            # Only earlier stages supply diffusion. Each row is a causal patch.
            next_cell_signal = (cell_signal * (1 - self.config.cell_diffusion)
                                if cell_signal is not None else None)
            growth = sorted((spec for spec in stage if spec.id in self.expert_gains), key=lambda spec: spec.id)
            optional = sorted((spec for spec in stage if spec.optional and spec not in growth),
                              key=lambda spec: spec.id)
            selected = {}
            if optional and self.config.optional_limit:
                scores = (
                    self._router_scores(optional, states)
                    if self.config.stage_routing
                    else torch.stack([self.routers[spec.id](states).squeeze(-1).sigmoid()
                                      for spec in optional], dim=1)
                )
                if self.config.stage_routing:
                    stage_key = tuple(spec.id for spec in optional)
                    bias_name = self._routing_bias_names.get(stage_key)
                    selection_scores = (scores + getattr(self, bias_name)[None, :]
                                        if bias_name is not None else scores)
                    chosen = (
                        selection_scores.argmax(dim=1, keepdim=True)
                        == torch.arange(len(optional), device=selection_scores.device)
                    )
                    chosen &= lengths[:, None] >= lengths.new_tensor([spec.min_bytes for spec in optional])
                    if self.training and bias_name is not None:
                        counts = chosen.sum(dim=0).detach().to(dtype=torch.float32)
                        with self._route_count_lock:
                            existing = self._stage_route_counts.get(stage_key)
                            self._stage_route_counts[stage_key] = counts if existing is None else existing + counts
                        if len(optional) > 1 and len(states):
                            probs_norm = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                            frac = chosen.to(scores.dtype).mean(dim=0)
                            mean_prob = probs_norm.mean(dim=0)
                            lb = (len(optional) * (frac * mean_prob).sum() - 1.0).clamp_min(0.0)
                            lb_list = getattr(self._thread_state, "lb_losses", None)
                            if lb_list is not None:
                                lb_list.append(lb)
                elif self.config.router_quota:
                    chosen = quota_routes(scores, self.config.router_quota)
                else:
                    minimum = lengths.new_tensor([spec.min_bytes for spec in optional])
                    allowed = (lengths[:, None] >= minimum) & (scores > self.config.route_threshold)
                    order = scores.masked_fill(~allowed, -1).argsort(dim=1, descending=True, stable=True)
                    ranks = order.argsort(dim=1)
                    chosen = allowed & (ranks < remaining[:, None])
                remaining = remaining - chosen.sum(dim=1)
                selected = {spec.id: (chosen[:, col], scores[:, col])
                            for col, spec in enumerate(optional)}
            for spec in stage:
                all_patches = torch.ones_like(lengths, dtype=torch.bool)
                active, gain = selected.get(spec.id, (all_patches & (not spec.optional and spec not in growth), None))
                if group_choices is not None:
                    active = group_choices == layer // (len(stages) // groups)
                execution[spec.id] = active
                indices = active.nonzero().flatten()
                uses[spec.id] += len(indices)
                if len(indices):
                    block_input = states.index_select(0, indices)
                    block_arg = block_input
                    if cell_signal is not None and self.cell_inherited.get(spec.id) is False:
                        block_arg = block_input + self.config.cell_diffusion * cell_signal.index_select(0, indices)
                    basis_key = self._block_basis_key.get(spec.id)
                    shared_basis = self.stage_bases[basis_key] if basis_key is not None else None
                    transformed = (self.blocks[spec.weight](block_arg, shared_basis=shared_basis)
                                   if shared_basis is not None else self.blocks[spec.weight](block_arg))
                    if gain is not None and self.training:
                        selected_gain = gain[indices, None]
                        if self.config.router_quota or self.config.stage_routing:
                            # Preserve the inference path while training the router.
                            transformed = transformed + (selected_gain - selected_gain.detach()) * (
                                transformed - block_input
                            )
                        else:
                            transformed = block_input + selected_gain * (transformed - block_input)
                    if group_gains is not None and self.training:
                        # Use the same hard path in training and inference while
                        # giving the selected router probability a gradient.
                        selected_gain = group_gains[indices, None]
                        transformed = transformed + (selected_gain - selected_gain.detach()) * (
                            transformed - block_input
                        )
                    states = states.index_copy(0, indices, transformed)
                    if cell_signal is not None and self.cell_inherited.get(spec.id) is True:
                        next_cell_signal = next_cell_signal.index_copy(0, indices, transformed - block_input)
            cell_signal = next_cell_signal
            if growth:
                scores = self._router_scores(growth, states)
                choices = scores.argmax(dim=1)
                for index, spec in enumerate(growth):
                    active = choices == index
                    execution[spec.id] = active
                    indices = active.nonzero().flatten()
                    uses[spec.id] += len(indices)
                    if len(indices):
                        block_input = states.index_select(0, indices)
                        delta = self.blocks[spec.weight](block_input) - block_input
                        gain = self.expert_gains[spec.id].tanh()
                        if self.training:
                            probability = scores[indices, index, None]
                            gain = gain + (probability - probability.detach())
                        states = states.index_copy(0, indices, block_input + gain * delta)
                    if self.expert_gains[spec.id].detach().item() == 0:
                        execution[spec.id] = torch.zeros_like(active)
        return states, execution

    def route_unit(self, states, lengths, uses, stages):
        count = self.config.layer_loop_count
        start = self.config.layer_loop_start
        width = self.config.layer_loop_layers
        self._thread_state.loop_aux_loss = None
        self._thread_state.route_aux_loss = None
        self._thread_state.lb_losses = []
        self._thread_state.mean_loop_depth = 1.0
        if count == 1:
            states, flags = self.route_unit_once(states, lengths, uses, stages)
            if self._thread_state.lb_losses:
                self._thread_state.route_aux_loss = 0.6 * torch.stack(self._thread_state.lb_losses).mean()
            return states, flags, ()
        before, body, after = stages[:start], stages[start:start + width], stages[start + width:]
        flags = {}
        if before:
            states, current = self.route_unit_once(states, lengths, uses, before)
            flags.update(current)
        if getattr(self, "loop_gate", None) is not None and len(states):
            states, current = self.route_unit_once(states, lengths, uses, body)
            flags.update(current)
            active = torch.ones(len(states), dtype=torch.bool, device=states.device)
            ponder_terms = []
            realized_extra = 0.0
            for step in range(1, count):
                probs = self._loop_gate_probs(states)
                ponder_terms.append((probs * active.to(probs.dtype)).mean())
                continue_mask = active & (probs.detach() >= 0.5)
                indices = continue_mask.nonzero().flatten()
                realized_extra += len(indices) / len(states)
                if len(indices):
                    sub_states = states.index_select(0, indices)
                    sub_lengths = lengths.index_select(0, indices)
                    refined, _ = self.route_unit_once(sub_states, sub_lengths, uses, body)
                    eta = 1.0 / (count - step)
                    delta = eta * (refined - sub_states)
                    if self.training:
                        p_sub = probs.index_select(0, indices)
                        delta = delta * (1.0 + (p_sub - p_sub.detach()))[:, None]
                    states = states.index_copy(0, indices, sub_states + delta)
                active = continue_mask
            expected_depth = 1.0 + torch.stack(ponder_terms).sum()
            target_rate = (self.config.adaptive_loop_target - 1.0) / max(1, count - 1)
            mean_p = torch.stack(ponder_terms).mean()
            hard_rate = realized_extra / max(1, count - 1)
            hard_term = (
                (hard_rate / max(target_rate, 1e-4)) * mean_p
                + ((1.0 - hard_rate) / max(1.0 - target_rate, 1e-4)) * (1.0 - mean_p)
            )
            self._thread_state.loop_aux_loss = (
                (expected_depth - self.config.adaptive_loop_target).square()
                + 0.25 * hard_term
            )
            self._thread_state.mean_loop_depth = 1.0 + realized_extra
            if after:
                states, current = self.route_unit_once(states, lengths, uses, after)
                flags.update(current)
            if self._thread_state.lb_losses:
                self._thread_state.route_aux_loss = 0.6 * torch.stack(self._thread_state.lb_losses).mean()
            return states, flags, ()
        self._thread_state.mean_loop_depth = float(count)
        loop_outputs = []
        for step in range(count):
            prediction, current = self.route_unit_once(states, lengths, uses, body)
            flags.update(current)
            loop_outputs.append(prediction)
            eta = 1 / (count - step)
            states = states + eta * (prediction - states)
        if after:
            states, current = self.route_unit_once(states, lengths, uses, after)
            flags.update(current)
        if self._thread_state.lb_losses:
            self._thread_state.route_aux_loss = 0.6 * torch.stack(self._thread_state.lb_losses).mean()
        return states, flags, tuple(loop_outputs)

    def route_dna(self, index, states, lengths, uses):
        key = str(index)
        if (not self.training and key in self.dna_growth_gains
                and self.dna_growth_gains[key].detach().item() == 0):
            return states, {}, ()
        transformed, flags, loops = self.route_unit(states, lengths, uses, self.dna_stages[index])
        if key in self.dna_growth_gains:
            transformed = states + self.dna_growth_gains[key] * (transformed - states)
        return transformed, flags, loops

    def route_segment(self, states, lengths, uses, offsets, start, count, order):
        indices_in_segment = range(start, start + count)
        if not self.training and all(
            str(index) in self.dna_growth_gains and self.dna_growth_gains[str(index)].detach().item() == 0
            for index in indices_in_segment
        ):
            return states, {}, ()
        if order == "fixed" or count == 1:
            execution = {}
            loop_outputs = ()
            for index in indices_in_segment:
                states, flags, current_loops = self.route_dna(index, states, lengths, uses)
                execution.update(flags)
                loop_outputs = current_loops or loop_outputs
            return states, execution, loop_outputs

        # Patches with the same causal content key share an attention stream.
        output = states
        execution = {spec.id: torch.zeros_like(lengths, dtype=torch.bool)
                     for dna in self.dna_stages[start:start + count] for stage in dna for spec in stage}
        for offset in range(count):
            indices = (offsets == offset).nonzero().flatten()
            if not len(indices):
                continue
            stream = states.index_select(0, indices)
            size = lengths.index_select(0, indices)
            for index in range(count):
                dna_index = start + (index + offset) % count
                stream, flags, _ = self.route_dna(dna_index, stream, size, uses)
                for name, active in flags.items():
                    execution[name] = execution[name].index_copy(0, indices, active)
            output = output.index_copy(0, indices, stream)
        return output, execution, ()

    def route_unit_once_batched(self, states_b, valid_mask, lengths_b, uses, stages):
        """Batched routing over [B, P, D] with packed per-expert causal sequences."""
        bsz, max_p, width = states_b.shape
        device = states_b.device
        for stage in stages:
            optional = sorted((spec for spec in stage if spec.optional), key=lambda spec: spec.id)
            required = [spec for spec in stage if not spec.optional]

            if required and not optional and len(required) == 1:
                spec = required[0]
                active_count = int(valid_mask.sum().item())
                uses[spec.id] += active_count
                if active_count:
                    states_b = self.blocks[spec.weight](states_b)
                    states_b = states_b * valid_mask.unsqueeze(-1).to(states_b.dtype)
                continue

            if optional and self.config.optional_limit:
                scores = self._router_scores(optional, states_b)
                stage_key = tuple(spec.id for spec in optional)
                bias_name = self._routing_bias_names.get(stage_key)
                selection_scores = (
                    scores + getattr(self, bias_name)[None, None, :]
                    if bias_name is not None else scores
                )
                chosen = (
                    selection_scores.argmax(dim=-1, keepdim=True)
                    == torch.arange(len(optional), device=device)
                )
                min_bytes = lengths_b.new_tensor([spec.min_bytes for spec in optional])
                chosen = chosen & valid_mask.unsqueeze(-1) & (lengths_b.unsqueeze(-1) >= min_bytes[None, None, :])
                if self.training and bias_name is not None:
                    counts = chosen.sum(dim=(0, 1)).detach().to(dtype=torch.float32)
                    with self._route_count_lock:
                        existing = self._stage_route_counts.get(stage_key)
                        self._stage_route_counts[stage_key] = counts if existing is None else existing + counts
                    if len(optional) > 1:
                        denom = valid_mask.sum().clamp_min(1).to(scores.dtype)
                        valid_f = valid_mask.unsqueeze(-1).to(scores.dtype)
                        probs_norm = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                        frac = chosen.to(scores.dtype).sum(dim=(0, 1)) / denom
                        mean_prob = (probs_norm * valid_f).sum(dim=(0, 1)) / denom
                        lb = (len(optional) * (frac * mean_prob).sum() - 1.0).clamp_min(0.0)
                        lb_list = getattr(self._thread_state, "lb_losses", None)
                        if lb_list is not None:
                            lb_list.append(lb)

                next_states = states_b.clone()
                for col, spec in enumerate(optional):
                    mask_c = chosen[:, :, col]
                    row_counts = mask_c.sum(dim=1)
                    total_c = int(row_counts.sum().item())
                    uses[spec.id] += total_c
                    if not total_c:
                        continue
                    active_rows = row_counts.nonzero().flatten()
                    sub_mask = mask_c.index_select(0, active_rows)
                    sub_states = states_b.index_select(0, active_rows)
                    max_k = int(row_counts.index_select(0, active_rows).max().item())
                    row_idx, patch_idx = sub_mask.nonzero(as_tuple=True)
                    col_idx = (sub_mask.cumsum(dim=1) - 1)[row_idx, patch_idx]
                    packed = sub_states.new_zeros(len(active_rows), max_k, width)
                    packed[row_idx, col_idx] = sub_states[row_idx, patch_idx]
                    basis_key = self._block_basis_key.get(spec.id)
                    shared_basis = self.stage_bases[basis_key] if basis_key is not None else None
                    block = self.blocks[spec.weight]
                    transformed = (
                        block(packed, shared_basis=shared_basis)
                        if shared_basis is not None else block(packed)
                    )
                    out_vals = transformed[row_idx, col_idx]
                    in_vals = sub_states[row_idx, patch_idx]
                    if self.training:
                        g = scores.index_select(0, active_rows)[row_idx, patch_idx, col].unsqueeze(-1)
                        out_vals = out_vals + (g - g.detach()) * (out_vals - in_vals)
                    next_states[active_rows[row_idx], patch_idx] = out_vals
                states_b = next_states

            for spec in required:
                active_count = int(valid_mask.sum().item())
                uses[spec.id] += active_count
                if active_count:
                    states_b = self.blocks[spec.weight](states_b)
                    states_b = states_b * valid_mask.unsqueeze(-1).to(states_b.dtype)
        return states_b

    def route_unit_batched(self, states_b, valid_mask, lengths_b, uses, stages):
        """Batched stage + adaptive/fixed loop routing over [B, P, D]."""
        count = self.config.layer_loop_count
        start = self.config.layer_loop_start
        width = self.config.layer_loop_layers
        self._thread_state.loop_aux_loss = None
        self._thread_state.route_aux_loss = None
        self._thread_state.lb_losses = []
        self._thread_state.mean_loop_depth = 1.0
        if count == 1:
            states_b = self.route_unit_once_batched(states_b, valid_mask, lengths_b, uses, stages)
            if self._thread_state.lb_losses:
                self._thread_state.route_aux_loss = 0.6 * torch.stack(self._thread_state.lb_losses).mean()
            return states_b, ()
        before, body, after = stages[:start], stages[start:start + width], stages[start + width:]
        if before:
            states_b = self.route_unit_once_batched(states_b, valid_mask, lengths_b, uses, before)
        if getattr(self, "loop_gate", None) is not None and states_b.size(1) > 0:
            states_b = self.route_unit_once_batched(states_b, valid_mask, lengths_b, uses, body)
            active = valid_mask.clone()
            ponder_terms = []
            realized_extra = 0.0
            total_valid = float(valid_mask.sum().clamp_min(1).item())
            for step in range(1, count):
                probs = self._loop_gate_probs(states_b)
                row_valid = valid_mask.sum(dim=1).clamp_min(1).to(probs.dtype)
                row_mean_p = (probs * active.to(probs.dtype)).sum(dim=1) / row_valid
                ponder_terms.append(row_mean_p.mean())
                continue_mask = active & (probs.detach() >= 0.5)
                row_counts = continue_mask.sum(dim=1)
                total_cont = int(row_counts.sum().item())
                realized_extra += total_cont / total_valid
                if total_cont:
                    active_rows = row_counts.nonzero().flatten()
                    sub_mask = continue_mask.index_select(0, active_rows)
                    sub_states = states_b.index_select(0, active_rows)
                    sub_lengths = lengths_b.index_select(0, active_rows)
                    max_k = int(row_counts.index_select(0, active_rows).max().item())
                    row_idx, patch_idx = sub_mask.nonzero(as_tuple=True)
                    col_idx = (sub_mask.cumsum(dim=1) - 1)[row_idx, patch_idx]
                    packed_s = sub_states.new_zeros(len(active_rows), max_k, states_b.size(2))
                    packed_l = sub_lengths.new_zeros(len(active_rows), max_k)
                    packed_v = sub_mask.new_zeros(len(active_rows), max_k)
                    packed_s[row_idx, col_idx] = sub_states[row_idx, patch_idx]
                    packed_l[row_idx, col_idx] = sub_lengths[row_idx, patch_idx]
                    packed_v[row_idx, col_idx] = True
                    refined = self.route_unit_once_batched(packed_s, packed_v, packed_l, uses, body)
                    eta = 1.0 / (count - step)
                    in_vals = sub_states[row_idx, patch_idx]
                    delta = eta * (refined[row_idx, col_idx] - in_vals)
                    if self.training:
                        p_sub = probs.index_select(0, active_rows)[row_idx, patch_idx].unsqueeze(-1)
                        delta = delta * (1.0 + (p_sub - p_sub.detach()))
                    next_states = states_b.clone()
                    next_states[active_rows[row_idx], patch_idx] = in_vals + delta
                    states_b = next_states
                active = continue_mask
            expected_depth = 1.0 + torch.stack(ponder_terms).sum()
            target_rate = (self.config.adaptive_loop_target - 1.0) / max(1, count - 1)
            mean_p = torch.stack(ponder_terms).mean()
            hard_rate = realized_extra / max(1, count - 1)
            hard_term = (
                (hard_rate / max(target_rate, 1e-4)) * mean_p
                + ((1.0 - hard_rate) / max(1.0 - target_rate, 1e-4)) * (1.0 - mean_p)
            )
            self._thread_state.loop_aux_loss = (
                (expected_depth - self.config.adaptive_loop_target).square()
                + 0.25 * hard_term
            )
            self._thread_state.mean_loop_depth = 1.0 + realized_extra
            if after:
                states_b = self.route_unit_once_batched(states_b, valid_mask, lengths_b, uses, after)
            if self._thread_state.lb_losses:
                self._thread_state.route_aux_loss = 0.6 * torch.stack(self._thread_state.lb_losses).mean()
            return states_b, ()
        self._thread_state.mean_loop_depth = float(count)
        loop_outputs = []
        for step in range(count):
            prediction = self.route_unit_once_batched(states_b, valid_mask, lengths_b, uses, body)
            loop_outputs.append(prediction)
            eta = 1.0 / (count - step)
            states_b = states_b + eta * (prediction - states_b)
        if after:
            states_b = self.route_unit_once_batched(states_b, valid_mask, lengths_b, uses, after)
        if self._thread_state.lb_losses:
            self._thread_state.route_aux_loss = 0.6 * torch.stack(self._thread_state.lb_losses).mean()
        return states_b, tuple(loop_outputs)

