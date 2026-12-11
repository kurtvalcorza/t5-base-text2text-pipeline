"""T5 must run eager attention, as it did under transformers 4.57.6 (5.x defaults it to sdpa). The package
loader runs on a tiny random T5 snapshot written here, so no weights are downloaded."""

from __future__ import annotations

import hashlib
import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

import t5_base_text2text_pipeline.pipeline as pl  # noqa: E402

PIPELINE = pl.T5BaseText2TextPipeline


@pytest.fixture
def snapshot(tmp_path):
    root = tmp_path / "snapshot"
    root.mkdir()
    words = ["<pad>", "</s>", "<unk>", *(f"▁w{i}" for i in range(40))]  # T5's vocabulary layout
    raw = tokenizers.Tokenizer(tokenizers.models.Unigram([(word, 0.0) for word in words], unk_id=2))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Metaspace()
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    ).save_pretrained(root)
    config = transformers.T5Config(
        vocab_size=len(words),
        d_model=16,
        d_kv=8,
        d_ff=32,
        num_layers=2,
        num_heads=2,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
    )
    torch.manual_seed(0)
    transformers.T5ForConditionalGeneration(config).save_pretrained(root)
    files = [
        {"path": f.name, "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
        for f in sorted(root.iterdir())
    ]
    manifest = {"modelId": pl.MODEL_ID, "revision": pl.MODEL_REVISION, "files": files}
    (root / pl.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    return root


def attention_implementations(model):
    return {str(m.config._attn_implementation) for m in model.modules() if hasattr(m, "config")}


def load(snapshot, monkeypatch):
    """Load through the package and return the model it built."""
    built = []
    cls = transformers.T5ForConditionalGeneration
    original = cls.from_pretrained.__func__

    def recording(klass, *args, **kwargs):
        built.append(original(klass, *args, **kwargs))
        return built[-1]

    monkeypatch.setattr(cls, "from_pretrained", classmethod(recording))
    PIPELINE.from_pretrained(device="cpu", weights_dir=snapshot)
    assert len(built) == 1
    return built[0]


def test_the_loader_runs_eager_attention_everywhere(snapshot, monkeypatch):
    assert attention_implementations(load(snapshot, monkeypatch)) == {"eager"}


def test_padding_in_a_mixed_length_batch_does_not_change_a_row(snapshot, monkeypatch):
    model = load(snapshot, monkeypatch)
    short, long = [5, 6, 7, 1], [8, 9, 10, 11, 12, 13, 14, 15, 1]
    padded = torch.tensor([short + [0] * (len(long) - len(short)), long])
    mask = (padded != 0).long()
    decoder = torch.tensor([[0, 5, 6]])
    with torch.inference_mode():
        batch = model(input_ids=padded, attention_mask=mask, decoder_input_ids=decoder.repeat(2, 1)).logits
        alone = model(input_ids=torch.tensor([short]), decoder_input_ids=decoder).logits
        unmasked = model(input_ids=padded, decoder_input_ids=decoder.repeat(2, 1)).logits
    torch.testing.assert_close(batch[:1], alone, atol=1e-5, rtol=0)
    assert (unmasked[:1] - alone).abs().max() > 1e-4  # the mask is what removes the padding


def test_a_pipeline_rebuilt_from_an_artifact_runs_eager_attention(snapshot, tmp_path, monkeypatch):
    monkeypatch.setattr(pl, "DECODER_LAYERS", 2)  # the tiny decoder's depth
    pipe = PIPELINE.from_pretrained(device="cpu", weights_dir=snapshot)
    records = [{"id": f"r{i}", "source": f"w{i} w{i + 1} w{i + 2}", "targets": [f"w{i}"]} for i in range(8)]
    pipe.adapt(records, None, prefix="title: ", epochs=1, batch_size=4, trainable_decoder_layers=1)
    artifact = pipe.save_artifact(tmp_path / "adapter")
    reloaded = PIPELINE.from_artifact(artifact, device="cpu", weights_dir=snapshot)
    assert attention_implementations(reloaded._model) == {"eager"}
    state, other = pipe._model.state_dict(), reloaded._model.state_dict()
    assert all(torch.equal(state[name], other[name]) for name in state)
