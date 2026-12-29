"""Tests for Phase 1 architecture: parallel scan, hybrid layout, ATG shared basis, dynamic chunking."""
import torch

from genseed.model.blt import BLT, Config
from genseed.model.block_options import BlockMemory, BlockPrecision, parallel_linear_scan
from genseed.inference.checkpoint import load, save
from genseed.eval.diagnostics import capture_diagnostics
from genseed.eval.evaluation import evaluate
from genseed.model.sequence import block_sequence, default_sequence
from genseed.train.training import Document, Trainer


DOC = Document("토끼는 숲 속에서 친구들과 함께 재미있게 놀았습니다. " * 4, "test")


def test_parallel_linear_scan_matches_sequential_loop():
    torch.manual_seed(7)
    a = torch.rand(19, 8, 4, requires_grad=True)
    b = torch.randn(19, 8, 4, requires_grad=True)
    out = parallel_linear_scan(a, b)

    state = torch.zeros(8, 4)
    ref_list = []
    for t in range(19):
        state = a[t] * state + b[t]
        ref_list.append(state)
    ref = torch.stack(ref_list)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)

    out.sum().backward()
    grad_a_par, grad_b_par = a.grad.clone(), b.grad.clone()
    a.grad = b.grad = None
    ref = torch.stack([
        (state := (a[t] * (state if t else torch.zeros(8, 4)) + b[t]))
        for t in range(19)
    ])
    ref.sum().backward()
    torch.testing.assert_close(grad_a_par, a.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(grad_b_par, b.grad, atol=1e-5, rtol=1e-5)


def test_selective_ssm_reports_retention_in_diagnostics():
    torch.manual_seed(7)
    model = BLT(default_sequence(4), Config(width=16, heads=4, kv_heads=2, memory="hash",
                                            block_recurrence="selective_ssm", block_state_size=2))
    with capture_diagnostics(model) as diag:
        evaluate(model, [DOC], 64)
    report = diag.report()
    retention_keys = [k for k in report["moments"] if k.endswith("/retention")]
    efold_keys = [k for k in report["moments"] if k.endswith("/efold_updates")]
    assert len(retention_keys) >= 1
    assert len(efold_keys) >= 1


def test_hybrid_layer_layout_removes_attention_on_feedforward_layers():
    seq = block_sequence(8, 20, attention_every=2)
    model = BLT(seq, Config(width=16, heads=4, kv_heads=2, memory="hash",
                            block_recurrence="selective_ssm", stage_routing=True))
    # Layer 0 (input), 2, 4, 6, 7 (finish) have attention; layers 1, 3, 5 are feedforward (no attention)
    assert model.blocks["input"].attention is not None
    assert model.blocks["context"].attention is None
    assert model.blocks["expert_2_0"].attention is not None
    assert model.blocks["expert_3_0"].attention is None
    assert model.blocks["finish"].attention is not None
    # Recurrence is still active on feedforward layers
    assert model.blocks["context"].recurrent is not None
    assert model.blocks["expert_3_0"].recurrent is not None
    out = model(torch.tensor([list(DOC.data[:48])], dtype=torch.long))
    assert out.logits.shape == (1, 48, 256)


def test_atg_shared_basis_reduces_params_and_trains(tmp_path):
    torch.manual_seed(7)
    seq = block_sequence(4, 9)  # 6 experts in layer 2
    base = BLT(seq, Config(width=32, heads=4, kv_heads=2, memory="hash", stage_routing=True,
                           shared_basis_rank=0))
    shared = BLT(seq, Config(width=32, heads=4, kv_heads=2, memory="hash", stage_routing=True,
                             shared_basis_rank=8, routing_balance_rate=0.01))
    base_params = sum(p.numel() for p in base.parameters())
    shared_params = sum(p.numel() for p in shared.parameters())
    assert shared_params < base_params
    assert "stage_2" in shared.stage_bases

    trainer = Trainer(shared, lr=0.003, limit=64, optimizer_name="muon")
    losses = trainer.train([DOC], 2)
    assert all(torch.isfinite(torch.tensor(loss)) for loss in losses)
    path = tmp_path / "shared.pt"
    save(path, trainer, "demo")
    restored, _ = load(path, "demo")
    assert restored.model.config.shared_basis_rank == 8


def test_dynamic_chunking_is_causal_trains_router_and_resumes(tmp_path):
    torch.manual_seed(7)
    cfg = Config(width=16, heads=4, kv_heads=2, memory="hash", patching="dynamic",
                 patch_size=8, min_patch_size=2, dynamic_target_bytes=5.0)
    model = BLT(default_sequence(4), cfg).eval()
    prefix = list(DOC.data[:32])
    a = torch.tensor([prefix + [ord("A")] * 16], dtype=torch.long)
    b = torch.tensor([prefix + [ord("Z")] * 16], dtype=torch.long)
    with torch.no_grad():
        logits_a = model(a).logits[0, :32]
        logits_b = model(b).logits[0, :32]
    torch.testing.assert_close(logits_a, logits_b, atol=1e-5, rtol=1e-5)

    model.train()
    before = model.chunker.router.weight.detach().clone()
    trainer = Trainer(model, lr=0.01, limit=64, optimizer_name="adamw")
    trainer.train([DOC], 2)
    assert not torch.equal(before, model.chunker.router.weight.detach())

    path = tmp_path / "dynamic.pt"
    save(path, trainer, "demo")
    restored, _ = load(path, "demo")
    assert restored.model.config.patching == "dynamic"
    assert restored.model.chunker is not None


def test_adaptive_layer_looping_is_causal_trains_gate_and_resumes(tmp_path):
    torch.manual_seed(7)
    seq = block_sequence(8, 12, attention_every=2)
    cfg = Config(
        width=16, heads=4, kv_heads=2, memory="hash", stage_routing=True,
        block_recurrence="selective_ssm",
        layer_loop_start=2, layer_loop_layers=3, layer_loop_count=2,
        adaptive_loop_target=1.4,
    )
    model = BLT(seq, cfg).eval()
    # Give loop_gate nonzero weights so different patches make different loop decisions
    with torch.no_grad():
        model.loop_gate.weight.normal_(0, 0.5)
    prefix = list(DOC.data[:32])
    a = torch.tensor([prefix + [ord("A")] * 16], dtype=torch.long)
    b = torch.tensor([prefix + [ord("Z")] * 16], dtype=torch.long)
    with torch.no_grad():
        logits_a = model(a).logits[0, :32]
        logits_b = model(b).logits[0, :32]
    torch.testing.assert_close(logits_a, logits_b, atol=1e-5, rtol=1e-5)

    model.train()
    before_bias = model.loop_gate.bias.detach().clone()
    trainer = Trainer(model, lr=0.01, limit=64, optimizer_name="muon")
    trainer.train([DOC], 2)
    assert not torch.equal(before_bias, model.loop_gate.bias.detach())

    path = tmp_path / "adaptive_loop.pt"
    save(path, trainer, "demo")
    restored, _ = load(path, "demo")
    assert restored.model.config.adaptive_loop_target == 1.4
    assert restored.model.loop_gate is not None


def test_batch_objective_matches_per_document_byte_objective():
    from genseed.train.objectives import batch_objective, byte_objective

    torch.manual_seed(7)
    seq = block_sequence(8, 12, attention_every=2)
    cfg = Config(
        width=16, heads=4, kv_heads=2, memory="hash", stage_routing=True,
        shared_basis_rank=4, block_recurrence="selective_ssm",
        layer_loop_start=2, layer_loop_layers=3, layer_loop_count=2,
        adaptive_loop_target=1.4, patching="dynamic", patch_size=8, min_patch_size=2,
    )
    model = BLT(seq, cfg).eval()
    d1 = ("토끼는 숲 속에서 친구들과 놀았습니다. " * 2).encode("utf-8")
    d2 = ("오늘은 날씨가 매우 맑고 따뜻합니다.").encode("utf-8")
    batch = [(d1, 1), (d2, 1)]
    with torch.no_grad():
        b_loss, b_bytes, _, _ = batch_objective(model, batch)
        l1, n1, _ = byte_objective(model, d1, 1)
        l2, n2, _ = byte_objective(model, d2, 1)
    assert b_bytes == n1 + n2
    torch.testing.assert_close(b_loss, l1 + l2, atol=1e-4, rtol=1e-4)

    # Also verify training-mode batched routing backward pass (including adaptive loop & shared basis)
    model.train()
    with torch.no_grad():
        model.loop_gate.weight.normal_(0, 0.5)
    loss_train, _, _, _ = batch_objective(model, batch)
    loss_train.backward()
    assert model.loop_gate.bias.grad is not None
    assert model.chunker.router.weight.grad is not None
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.stage_bases.parameters())


def test_router_scores_resist_saturation_and_bias_clamps():
    config = Config(
        width=32, heads=4, patch_size=4, min_patch_size=2,
        stage_routing=True, routing_balance_rate=0.2,
    )
    model = BLT(block_sequence(4, 8), config)
    optional = [spec for spec in model.layout.stages[2] if spec.optional]
    huge_states = torch.randn(6, 32) * 500.0
    scores = model._router_scores(optional, huge_states)
    assert float(scores.min().item()) > 0.01
    assert float(scores.max().item()) < 0.99

    stage_key = tuple(spec.id for spec in optional)
    bias = getattr(model, model._routing_bias_names[stage_key])
    for _ in range(10):
        model._stage_route_counts[stage_key] = torch.tensor([100.0] + [0.0] * (len(optional) - 1))
        model.update_routing_biases()
    assert float(bias.abs().max().item()) <= 0.35 + 1e-6


def test_load_balance_aux_and_adaptive_loop_no_deadlock():
    torch.manual_seed(11)
    config = Config(
        width=32, heads=4, patch_size=4, min_patch_size=2,
        patching="dynamic", dynamic_target_bytes=3.0,
        stage_routing=True, routing_balance_rate=0.01,
        layer_loop_start=1, layer_loop_layers=2,
        layer_loop_count=2, adaptive_loop_target=1.4,
    )
    model = BLT(block_sequence(4, 8), config)
    model.train()
    tokens = torch.tensor([list(DOC.data[:80]), list(DOC.data[20:100])], dtype=torch.long)
    out = model(tokens)
    assert out.aux_loss is not None
    assert float(out.aux_loss.item()) > 0.0
    (out.logits.mean() + out.aux_loss).backward()
    assert model.loop_gate.bias.grad is not None
    assert abs(float(model.loop_gate.bias.grad.item())) > 1e-6
    assert any(
        r.weight.grad is not None and float(r.weight.grad.abs().sum().item()) > 0.0
        for r in model.routers.values()
    )


def test_atg_stiefel_basis_rope_qknorm_and_ssm_spectrum():
    torch.manual_seed(13)
    config = Config(
        width=32, heads=4, kv_heads=2, patch_size=4, min_patch_size=2,
        stage_routing=True, routing_balance_rate=0.01, shared_basis_rank=8,
        block_recurrence="selective_ssm", block_state_size=4,
    )
    model = BLT(block_sequence(4, 8), config)
    # 1. Stiefel orthogonal initialization: B @ B^T == I
    for basis in model.stage_bases.values():
        gram = basis.weight @ basis.weight.T
        torch.testing.assert_close(gram, torch.eye(8), atol=1e-5, rtol=1e-5)
    # 2. Multi-scale log_a spectrum across state_size
    ssm = next(b.recurrent for b in model.blocks.values() if b.recurrent is not None)
    assert float(ssm.log_a[0, 0].item()) < -1.5
    assert float(ssm.log_a[0, -1].item()) > 1.0
    # 3. Spherical routing scale invariance
    optional = [spec for spec in model.layout.stages[2] if spec.optional]
    x = torch.randn(5, 32)
    torch.testing.assert_close(
        model._router_scores(optional, x),
        model._router_scores(optional, x * 100.0),
        atol=1e-5, rtol=1e-5,
    )
    # 4. Forward + backward with RoPE, QK-Norm, Stiefel aux loss, router ortho, and singularity-free ZOH
    model.train()
    # Make two routers collinear so spherical router orthogonality penalty is strictly positive.
    with torch.no_grad():
        r0, r1 = model.routers[optional[0].id], model.routers[optional[1].id]
        r1.weight.copy_(r0.weight)
    tokens = torch.tensor([list(DOC.data[:64]), list(DOC.data[16:80])], dtype=torch.long)
    out = model(tokens)
    assert out.aux_loss is not None and torch.isfinite(out.aux_loss)
    (out.logits.mean() + out.aux_loss).backward()
    assert r0.weight.grad is not None and float(r0.weight.grad.abs().sum().item()) > 0.0
    assert r1.weight.grad is not None and float(r1.weight.grad.abs().sum().item()) > 0.0
    # 5. SwiGLU + LayerScale active on modern stage_routing / shared_basis blocks
    from genseed.model.blocks import SwiGLUFFN
    assert all(isinstance(b.ff, SwiGLUFFN) for b in model.blocks.values())
    assert all(b.ff_scale is not None for b in model.blocks.values())
    assert model.blocks["input"].ff_scale.grad is not None
    assert model.blocks["finish"].ff_scale.grad is not None
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_hybrid_block_sequence_distributes_remainder_to_attention_stages():
    seq = block_sequence(8, 46, attention_every=2)
    counts = [
        sum(1 for r in seq.rules if r.optional and r.start == layer)
        for layer in range(2, 7)
    ]
    assert counts == [9, 8, 9, 8, 9]
    kinds = [
        next(r.kind for r in seq.rules if r.optional and r.start == layer)
        for layer in range(2, 7)
    ]
    assert kinds == ["context", "feedforward", "context", "feedforward", "context"]
