"""FMA v2.5 fusion, optional pre-release history and three popularity bands."""

from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from .audio_cnn import AudioEncoder
from .ft import TabularEncoder


class ArtistEncoder(nn.Module):
    """Encode standardized values and their observation masks, one row per track."""

    output_dim = 16

    def __init__(self, history_dim):
        super().__init__()
        self.history_dim = history_dim
        self.net = nn.Sequential(nn.Linear(2 * history_dim, 32), nn.ReLU(),
                                 nn.Linear(32, self.output_dim))

    def forward(self, history, history_mask):
        if (history.ndim != 2 or history.shape[1] != self.history_dim
                or history_mask.shape != history.shape):
            raise ValueError("History and observation mask must both have shape [B,history_dim]")
        seen = history_mask.bool()
        values = history.masked_fill(~seen, 0)
        encoded = self.net(torch.cat([values, seen.to(values.dtype)], dim=1))
        # A completely missing row must contribute no learned bias.
        return encoded.masked_fill(~seen.any(dim=1, keepdim=True), 0)


def _regressor(width, head_dim, dropout):
    layer = nn.Linear(head_dim, 1)
    # Start all regressors on the same count scale without using target statistics.
    nn.init.constant_(layer.bias, 6.0)
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, head_dim), nn.ReLU(),
                         nn.Dropout(dropout), layer)


def _counts(raw):
    # expm1(softplus(raw)) == exp(raw). Convert before mixing in count space.
    # Keep exponentials in float32 even during mixed-precision training.
    return raw.float().clamp(-15, 15).exp()


class ArtistMoE(nn.Module):
    """Use one regression head, an auxiliary band classifier, or a soft mixture."""

    kind = "artist_moe"

    def __init__(self, n_genres, *, head="single", history_dim=0, channels=(32, 64, 128, 128),
                 n_features=148, d_token=64, n_blocks=2, n_heads=4, dropout=0.1,
                 include_genre=True, head_dim=64):
        super().__init__()
        if head not in ("single", "aux", "moe"):
            raise ValueError("head must be single, aux or moe")
        if history_dim < 0 or head_dim < 1 or n_genres < 1:
            raise ValueError("Invalid history, head or genre dimensions")
        self.head_type = head
        self.history_dim = history_dim
        self.include_genre = include_genre
        self.audio_encoder = AudioEncoder(channels)
        self.tabular_encoder = TabularEncoder(n_genres, n_features, d_token, n_blocks,
                                              n_heads, dropout, include_genre)
        self.artist_encoder = ArtistEncoder(history_dim) if history_dim else None
        width = self.audio_encoder.output_dim + self.tabular_encoder.output_dim
        if self.artist_encoder is not None:
            width += self.artist_encoder.output_dim
        self.regressors = nn.ModuleList(
            _regressor(width, head_dim, dropout) for _ in range(3 if head == "moe" else 1)
        )
        self.gate = None if head == "single" else nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))

    @property
    def gradcam_layer(self):
        return self.audio_encoder.gradcam_layer

    def forward_from_embeddings(self, audio_embedding, x_num, genre_id, history=None, history_mask=None):
        features = [audio_embedding, self.tabular_encoder(x_num, genre_id)]
        if (history is None) != (history_mask is None):
            raise ValueError("Supply both history and history_mask or omit both")
        if self.artist_encoder is not None:
            if history is None:
                features.append(x_num.new_zeros((len(x_num), self.artist_encoder.output_dim)))
            else:
                features.append(self.artist_encoder(history, history_mask))
        elif history is not None and history.numel():
            raise ValueError("This model was built without history features")
        fused = torch.cat(features, dim=1)
        values = _counts(torch.cat([layer(fused) for layer in self.regressors], dim=1))
        logits = self.gate(fused).float() if self.gate is not None else None
        probs = torch.softmax(logits, dim=1) if logits is not None else None
        experts = values if self.head_type == "moe" else None
        prediction = (probs * experts).sum(dim=1) if experts is not None else values[:, 0]
        return {"prediction": prediction, "gate_logits": logits, "gate_probs": probs, "experts": experts}

    def forward(self, mel, x_num, genre_id, valid_frame_mask, history=None, history_mask=None):
        audio = self.audio_encoder(mel, valid_frame_mask)
        return self.forward_from_embeddings(audio, x_num, genre_id, history, history_mask)


def _distance(prediction, target, objective, power):
    if objective == "log_mse":
        return (prediction.log1p() - target.log1p()).square()
    if objective == "l1":
        return (prediction - target).abs()
    # Half deviances retain the target-only term so zero is a perfect fit.
    mu = prediction.clamp_min(1e-8)
    if objective == "poisson":
        # Keep zero-count labels out of log(0) in both forward and backward.
        log_ratio = target.clamp_min(1e-8).log() - mu.log()
        return (mu - target + target * log_ratio).clamp_min(0)
    if objective == "tweedie":
        if not 1 < power < 2:
            raise ValueError("Tweedie power must lie strictly between 1 and 2")
        a, b = 1 - power, 2 - power
        return (target.pow(b) / (a * b) - target * mu.pow(a) / a + mu.pow(b) / b).clamp_min(0)
    raise ValueError(f"Unknown regression objective: {objective}")


def regression_loss(outputs, target, grades, *, objective="log_mse", gate_weight=0.2,
                    expert_weight=0.2, tweedie_power=1.5):
    """Return unweighted per-track losses. Apply genre weights once to the total."""
    prediction = outputs["prediction"]
    if target.ndim != 1 or target.shape != prediction.shape or grades.shape != target.shape:
        raise ValueError("Expected [B] predictions, count targets and grades")
    target = target.float()
    regression = _distance(prediction, target, objective, tweedie_power)
    gate = torch.zeros_like(regression)
    expert = torch.zeros_like(regression)
    if outputs["gate_logits"] is not None:
        if not bool(((grades >= 1) & (grades <= 8) & (grades == grades.long())).all()):
            raise ValueError("Expected integer grades 1 through 8")
        bands = (grades.long() - 1) // 3
        gate = F.cross_entropy(outputs["gate_logits"], bands, reduction="none")
        if outputs["experts"] is not None:
            selected = outputs["experts"].gather(1, bands[:, None]).squeeze(1)
            expert = _distance(selected, target, objective, tweedie_power)
    total = regression + gate_weight * gate + expert_weight * expert
    return {"loss": total, "regression": regression, "gate": gate, "expert": expert}


@contextmanager
def _evaluation(model):
    # Some encoders can already be frozen in eval mode during fine-tuning.
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in modes:
            module.training = training


@torch.inference_mode(False)
def explain_inputs(model, batch, *, genre_id, history=None, history_mask=None):
    """Local input × gradient scores relative to zero in standardized feature space.

    Scores describe the final count prediction with genre and history held fixed.
    They are local sensitivities and need not sum to the prediction.
    """
    with _evaluation(model), torch.enable_grad():
        mel = batch["mel"].detach().clone().requires_grad_()
        numeric = batch["x_num"].detach().clone().requires_grad_()
        valid = batch["valid_frame_mask"].clone()
        output = model(mel, numeric, genre_id.clone(), valid,
                       history.detach().clone() if history is not None else None,
                       history_mask.clone() if history_mask is not None else None)
        dm, dx = torch.autograd.grad(output["prediction"].sum(), (mel, numeric))
    scores = (mel.detach() * dm).masked_fill(~valid[:, None, None, :].bool(), 0)
    return {"prediction": output["prediction"].detach(),
            "mel_frames": scores.sum((1, 2)), "mel_bands": scores.sum((1, 3)),
            "x_num": numeric.detach() * dx}


@torch.no_grad()
def compare_edits(model, original, edited, *, genre_id, history=None, history_mask=None):
    """Compare two batches with shared artist context and genre, in evaluation mode."""
    def predict(batch):
        return model(batch["mel"], batch["x_num"], genre_id, batch["valid_frame_mask"],
                     history, history_mask)

    with _evaluation(model):
        before, after = predict(original), predict(edited)
    gate_effect = expert_effect = None
    if before["experts"] is not None:
        # Symmetric decomposition: delta(p*y) = delta(p)*mean(y) + mean(p)*delta(y).
        p0, p1 = before["gate_probs"], after["gate_probs"]
        y0, y1 = before["experts"], after["experts"]
        gate_effect = ((p1 - p0) * (y0 + y1) * 0.5).sum(dim=1)
        expert_effect = ((p0 + p1) * (y1 - y0) * 0.5).sum(dim=1)
    return {"before": before, "after": after,
            "prediction_delta": after["prediction"] - before["prediction"],
            "gate_effect": gate_effect, "expert_effect": expert_effect}
