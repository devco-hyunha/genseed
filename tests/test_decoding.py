import pytest
import torch

from genseed.inference.checkpoint import load_for_generation, save
from genseed.inference.decoding import ByteSelector, DecodeOptions, continuation_metrics
from genseed.train.training import Trainer


def test_entropy_adaptive_decoding_is_reproducible(model):
    from genseed.inference.decoding import DecodeOptions
    network = model().eval()
    options = DecodeOptions(temperature=0.8, entropy_adaptive=True, seed=17)
    assert network.generate(b"abc", 8, options=options) == network.generate(b"abc", 8, options=options)


@pytest.mark.parametrize("lead,invalid,valid", [
    (224, 128, 160), (237, 160, 159), (240, 128, 144), (244, 144, 143),
])
def test_utf8_selector_filters_invalid_second_byte_and_incomplete_tail(lead, invalid, valid):
    logits = torch.zeros(256)
    logits[lead] = 10
    logits[ord("a")] = 1
    length = 3 if lead < 240 else 4
    assert ByteSelector(b"", DecodeOptions()).select(logits, length - 1) == ord("a")
    selector = ByteSelector(b"", DecodeOptions())
    assert selector.select(logits, length) == lead
    logits[invalid] = 20
    logits[valid] = 15
    assert selector.select(logits, length - 1) == valid


def test_checkpoint_sampling_is_deterministic_and_valid(tmp_path, model):
    trainer = Trainer(model())
    path = tmp_path / "inference.pt"
    save(path, trainer, "private dataset")
    generator = load_for_generation(path)
    prompt = "봄이 되면 ".encode()
    options = DecodeOptions(temperature=0.8, top_k=20, seed=42)
    response = generator.generate(prompt, 32, options=options)
    assert response == generator.generate(prompt, 32, options=options)
    assert len(response) == len(prompt) + 32
    assert response.decode("utf-8").startswith("봄이 되면 ")


def test_generation_metrics_count_characters_without_confusing_shared_byte_prefixes():
    distinct = continuation_metrics("가나다라마바사".encode())
    repeated = continuation_metrics("가는 가는 가는 ".encode())
    assert distinct["char_trigram_repetition"] == 0
    assert repeated["char_trigram_repetition"] > 0.5
    assert distinct["hangul"] == 7
    assert not continuation_metrics(b"\xff")["valid_utf8"]
    assert continuation_metrics("\ufffd".encode())["valid_utf8"]
