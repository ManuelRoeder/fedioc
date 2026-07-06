"""
FedIoC: client local training and server aggregation / campaign detection.
Implements Algorithm 1 from the paper.

IoC encoding mechanism: supervised contrastive loss (Khosla et al., NeurIPS 2020).
Within each training batch, flows matching locally observed STIX indicators form
the positive set.  The contrastive loss pulls same-IoC embeddings together and
pushes non-IoC embeddings away, encoding campaign identity directly into the gradient.
"""

from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering

from model import MLP, flat_params, load_params
from data import (
    Indicator,
    extract_ioc,
    extract_ioc_mask,
    extract_ioc_weights,
    featurize,
)


# ---------------------------------------------------------------------------
# Contrastive IoC loss
# ---------------------------------------------------------------------------

def ioc_contrastive_loss(embed: torch.Tensor,
                         ioc_mask: torch.Tensor,
                         tau: float,
                         weights: torch.Tensor = None) -> torch.Tensor:
    """
    Weighted supervised contrastive IoC loss (extension of Khosla et al., NeurIPS 2020).

    IoC-matched flows form the positive set.  Each anchor a is weighted by
    w_a = c_k * exp(-alpha * (t - t_k)) where (c_k, t_k) come from the STIX
    indicator that matched anchor a.  The weighted SupCon objective is

        L_IoC = -1/(Σ_a w_a) Σ_{a∈A} w_a · 1/|P(a)| Σ_{p∈P(a)} log [
                    exp(sim(z_a, z_p)/τ) / Σ_{b≠a} exp(sim(z_a, z_b)/τ) ]

    With weights ≡ 1 this reduces exactly to the uniform SupCon baseline.

    Args:
        embed:    (N, D) penultimate activations (not yet L2-normalised).
        ioc_mask: (N,)   bool — True for IoC-matched flows in this batch.
        tau:      contrastive temperature (typ. 0.05–0.2).
        weights:  (N,)   float ≥ 0; per-flow STIX-derived weight on IoC rows
                  and 0 elsewhere.  None → uniform 1 on IoC rows.

    Returns scalar loss (0 if fewer than 2 IoC-matched samples in batch
    or if all matched-anchor weights are zero).
    """
    n_ioc = ioc_mask.sum().item()
    if n_ioc < 2:
        return torch.tensor(0.0, device=embed.device)

    z = F.normalize(embed, dim=1)
    sim = z @ z.T / tau

    eye = torch.eye(len(z), dtype=torch.bool, device=embed.device)
    sim = sim.masked_fill(eye, float("-inf"))
    log_denom = torch.logsumexp(sim, dim=1)

    ioc_idx = ioc_mask.nonzero(as_tuple=True)[0]
    loss = torch.tensor(0.0, device=embed.device)
    weight_sum = 0.0

    for i in ioc_idx:
        pos_mask = ioc_mask.clone()
        pos_mask[i] = False
        n_pos = pos_mask.sum().item()
        if n_pos == 0:
            continue
        w_a = float(weights[i].item()) if weights is not None else 1.0
        if w_a <= 0.0:
            continue
        loss = loss - w_a * (sim[i][pos_mask] - log_denom[i]).mean()
        weight_sum += w_a

    if weight_sum == 0.0:
        return torch.tensor(0.0, device=embed.device)
    return loss / weight_sum


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class FedIoCClient:
    def __init__(self, client_id: int, df, scaler,
                 device: torch.device, cfg: dict):
        self.id = client_id
        self.df = df
        self.scaler = scaler
        self.device = device
        self.cfg = cfg

        if len(df) == 0:
            # Empty partition — contributes zero gradient, no IoC
            self.X = torch.zeros(0, 5, device=device)
            self.y = torch.zeros(0, dtype=torch.long, device=device)
            self.class_weights = torch.ones(2, dtype=torch.float32, device=device)
            self._iocs = []
            self.ioc_mask = torch.zeros(0, dtype=torch.bool, device=device)
            self._df = df.reset_index(drop=True)
            return

        X, y, _ = featurize(df, scaler)
        self.X = torch.tensor(X, device=device)
        self.y = torch.tensor(y, device=device)

        # class weights to handle botnet minority class (~2%)
        counts = np.bincount(y, minlength=2).astype(float)
        counts = np.where(counts == 0, 1.0, counts)
        self.class_weights = torch.tensor(
            counts.sum() / (2 * counts), dtype=torch.float32, device=device
        )

        # IoC: boolean mask over all training rows
        self._iocs = extract_ioc(df)
        raw_mask = extract_ioc_mask(df, self._iocs)
        self.ioc_mask = torch.tensor(raw_mask, dtype=torch.bool, device=device)
        # Cache the dataframe rows aligned with self.X for round-dependent
        # STIX weight recomputation in local_train (confidence × staleness).
        self._df = df.reset_index(drop=True)
        self._bidirectional = False

    # ------------------------------------------------------------------
    def _ioc_weight_tensor(self, current_round: int) -> torch.Tensor:
        """Per-row STIX weight w_a = c_k * exp(-alpha (t - t_k)); zero on non-IoC."""
        alpha = float(self.cfg.get("ioc_alpha", 0.0))
        w = extract_ioc_weights(
            self._df, self._iocs, current_round, alpha,
            bidirectional=getattr(self, "_bidirectional", False),
        )
        return torch.tensor(w, dtype=torch.float32, device=self.device)

    def _make_loader(self, X, y, ioc_mask, ioc_w):
        ds = torch.utils.data.TensorDataset(X, y, ioc_mask, ioc_w)
        return torch.utils.data.DataLoader(
            ds, batch_size=self.cfg["batch_size"], shuffle=True
        )

    # ------------------------------------------------------------------
    # Phase-2 positive-set hooks.  Default = IoC-matched flows with STIX
    # weights (the FedIoC behaviour).  Ablations override these to redefine
    # what the contrastive pass treats as the positive set, while sharing the
    # exact Phase-1 / two-pass / aggregation code below — so the only
    # difference from FedIoC is the positive-set definition (see
    # SupConLabelClient, the H1-vs-H2 control).
    def _phase2_enabled(self, use_ioc: bool) -> bool:
        """Whether the Phase-2 contrastive pass runs this round."""
        return bool(use_ioc and self._iocs)

    def _phase2_ready(self) -> bool:
        """Whether this client has any positive-set rows at all."""
        return bool(self.ioc_mask.any())

    def _phase2_positive(self, yb: torch.Tensor, mask_b: torch.Tensor,
                         w_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-batch (positive_mask, per-anchor weights) for the contrastive pass."""
        return mask_b, w_b

    # ------------------------------------------------------------------
    def local_train(self, global_weights: torch.Tensor,
                    current_round: int,
                    use_ioc: bool = True) -> torch.Tensor:
        """
        Two-pass gradient: g_total = g_CE + λ · g_IoC.

        Phase 1 — CE training on all data (pure classification, unaffected by IoC).
        Phase 2 — one IoC epoch from the same starting weights (campaign encoding).
        Adding the gradients rather than the losses guarantees classification
        quality is set entirely by Phase 1; the IoC term is a pure additive signal.
        """
        if len(self.X) == 0:
            return torch.zeros_like(global_weights)

        input_dim = self.X.shape[1]
        lam = self.cfg["lambda_dist"] if self._phase2_enabled(use_ioc) else 0.0

        # --- Phase 1: CE gradient (classification) ---
        model = MLP(input_dim).to(self.device)
        load_params(model, global_weights.clone())
        params_before = flat_params(model).clone()

        opt = torch.optim.Adam(model.parameters(), lr=self.cfg["lr"])
        ioc_w = self._ioc_weight_tensor(current_round)
        loader = self._make_loader(self.X, self.y, self.ioc_mask, ioc_w)

        model.train()
        for _ in range(self.cfg["local_epochs"]):
            for xb, yb, _, _ in loader:
                _, logits = model.forward_embed(xb)
                loss = F.cross_entropy(logits, yb, weight=self.class_weights)
                opt.zero_grad(); loss.backward(); opt.step()

        g_CE = params_before - flat_params(model)

        # --- Phase 2: IoC gradient (campaign encoding, one epoch from params_before) ---
        if lam > 0 and self._phase2_ready():
            model_ioc = MLP(input_dim).to(self.device)
            load_params(model_ioc, params_before.clone())
            opt_ioc = torch.optim.Adam(model_ioc.parameters(), lr=self.cfg["lr"])

            model_ioc.train()
            ioc_active = False
            for xb, yb, mask_b, w_b in loader:
                pos_mask, pos_w = self._phase2_positive(yb, mask_b, w_b)
                if not pos_mask.any():
                    continue
                embed, _ = model_ioc.forward_embed(xb)
                loss_ioc = ioc_contrastive_loss(
                    embed, pos_mask, self.cfg["tau"], weights=pos_w
                )
                if loss_ioc.item() > 0:
                    opt_ioc.zero_grad(); loss_ioc.backward(); opt_ioc.step()
                    ioc_active = True

            if ioc_active:
                g_IoC = params_before - flat_params(model_ioc)
                return g_CE + lam * g_IoC

        return g_CE


# ---------------------------------------------------------------------------
# FedProx client — proximal regularisation, no IoC loss
# ---------------------------------------------------------------------------

class FedProxClient(FedIoCClient):
    """FedProx: local loss augmented with (mu/2)||theta - theta_global||^2."""

    def local_train(self, global_weights: torch.Tensor,
                    current_round: int,
                    use_ioc: bool = False) -> torch.Tensor:
        if len(self.X) == 0:
            return torch.zeros_like(global_weights)

        mu = self.cfg.get("fedprox_mu", 0.01)

        model = MLP(self.X.shape[1]).to(self.device)
        load_params(model, global_weights.clone())
        params_before = flat_params(model).clone()
        global_ref = [p.clone().detach() for p in model.parameters()]

        opt = torch.optim.Adam(model.parameters(), lr=self.cfg["lr"])
        # FedProx uses no IoC; plain (X, y) DataLoader suffices
        ds = torch.utils.data.TensorDataset(self.X, self.y)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=self.cfg["batch_size"], shuffle=True
        )

        model.train()
        for _ in range(self.cfg["local_epochs"]):
            for xb, yb in loader:
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, weight=self.class_weights)
                prox = sum(
                    ((p - p0) ** 2).sum()
                    for p, p0 in zip(model.parameters(), global_ref)
                )
                loss = loss + (mu / 2) * prox
                opt.zero_grad(); loss.backward(); opt.step()

        return params_before - flat_params(model)


# ---------------------------------------------------------------------------
# IoC-oversampling baseline — data augmentation, no contrastive loss
# ---------------------------------------------------------------------------

class FedIoCOversampleClient(FedIoCClient):
    """
    Repeats IoC-matched flows k× in the training set (data-level IoC integration).
    Tests whether the contrastive mechanism specifically drives gradient alignment,
    vs. simply up-weighting IoC-relevant samples.
    """

    def local_train(self, global_weights: torch.Tensor,
                    current_round: int,
                    use_ioc: bool = True) -> torch.Tensor:
        if len(self.X) == 0:
            return torch.zeros_like(global_weights)

        model = MLP(self.X.shape[1]).to(self.device)
        load_params(model, global_weights.clone())
        params_before = flat_params(model).clone()

        if use_ioc and self.ioc_mask.any():
            oversample_k = self.cfg.get("oversample_k", 5)
            X_ioc = self.X[self.ioc_mask]
            y_ioc = self.y[self.ioc_mask]
            X_aug = torch.cat([self.X] + [X_ioc] * oversample_k, dim=0)
            y_aug = torch.cat([self.y] + [y_ioc] * oversample_k, dim=0)
        else:
            X_aug, y_aug = self.X, self.y

        ds = torch.utils.data.TensorDataset(X_aug, y_aug)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=self.cfg["batch_size"], shuffle=True
        )

        opt = torch.optim.Adam(model.parameters(), lr=self.cfg["lr"])
        model.train()
        for _ in range(self.cfg["local_epochs"]):
            for xb, yb in loader:
                loss = F.cross_entropy(model(xb), yb, weight=self.class_weights)
                opt.zero_grad(); loss.backward(); opt.step()

        return params_before - flat_params(model)


# ---------------------------------------------------------------------------
# SupCon-label client — H1-vs-H2 control (campaign encoding vs minority up-weighting)
# ---------------------------------------------------------------------------

class SupConLabelClient(FedIoCClient):
    """
    Confound control for "does the IoC machinery encode *campaign* identity, or
    is it just supervised-contrastive up-weighting of the shared minority
    (malicious) class?"

    Identical to FedIoCClient in every respect — same Phase-1 CE pass, same
    two-pass additive update g = g_CE + lambda * g_contrastive, same temperature,
    same server-side clustering — EXCEPT the Phase-2 positive set is defined by
    the malicious class label (y == 1) with uniform anchor weights, instead of
    by IoC-matched flows with STIX confidence weights.

    Interpretation (pre-registered, report either way):
      * FedIoC > SupCon-label  -> the indicator identity / confidence weighting
        carries signal beyond "malicious vs benign" (supports H1).
      * FedIoC ~= SupCon-label -> the clustering signal is minority-class
        contrastive up-weighting; the IoC framing adds nothing (supports H2).
    """

    def _phase2_enabled(self, use_ioc: bool) -> bool:
        # Positive set comes from the label, so no IoC indicators are required.
        return bool(use_ioc)

    def _phase2_ready(self) -> bool:
        # Need at least one malicious flow to form a positive set.
        return bool((self.y == 1).any())

    def _phase2_positive(self, yb: torch.Tensor, mask_b: torch.Tensor,
                         w_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = (yb == 1)
        return pos, pos.float()   # uniform weight 1.0 on malicious anchors


# ---------------------------------------------------------------------------
# FedProx + IoC client — proximal regularisation WITH contrastive IoC loss
# ---------------------------------------------------------------------------

class FedProxIoCClient(FedIoCClient):
    """
    FedProx base algorithm augmented with the IoC contrastive loss.

    Demonstrates that FedIoC is a drop-in plugin: the IoC objective is added
    on top of FedProx's proximal term without any other changes to the
    aggregation or communication protocol.

    Loss = L_CE + (mu/2)||theta - theta_global||^2 + lambda * L_IoC
    """

    def local_train(self, global_weights: torch.Tensor,
                    current_round: int,
                    use_ioc: bool = True) -> torch.Tensor:
        if len(self.X) == 0:
            return torch.zeros_like(global_weights)

        input_dim = self.X.shape[1]
        mu  = self.cfg.get("fedprox_mu", 0.01)
        lam = self.cfg["lambda_dist"] if (use_ioc and self._iocs) else 0.0

        # --- Phase 1: CE + proximal gradient ---
        model = MLP(input_dim).to(self.device)
        load_params(model, global_weights.clone())
        params_before = flat_params(model).clone()
        global_ref = [p.clone().detach() for p in model.parameters()]

        opt = torch.optim.Adam(model.parameters(), lr=self.cfg["lr"])
        ioc_w = self._ioc_weight_tensor(current_round)
        loader = self._make_loader(self.X, self.y, self.ioc_mask, ioc_w)

        model.train()
        for _ in range(self.cfg["local_epochs"]):
            for xb, yb, _, _ in loader:
                _, logits = model.forward_embed(xb)
                loss = F.cross_entropy(logits, yb, weight=self.class_weights)
                prox = sum(((p - p0) ** 2).sum()
                           for p, p0 in zip(model.parameters(), global_ref))
                loss = loss + (mu / 2) * prox
                opt.zero_grad(); loss.backward(); opt.step()

        g_CE = params_before - flat_params(model)

        # --- Phase 2: IoC gradient (additive, one epoch from params_before) ---
        if lam > 0 and self.ioc_mask.any():
            model_ioc = MLP(input_dim).to(self.device)
            load_params(model_ioc, params_before.clone())
            opt_ioc = torch.optim.Adam(model_ioc.parameters(), lr=self.cfg["lr"])

            model_ioc.train()
            ioc_active = False
            for xb, yb, mask_b, w_b in loader:
                if not mask_b.any():
                    continue
                embed, _ = model_ioc.forward_embed(xb)
                loss_ioc = ioc_contrastive_loss(
                    embed, mask_b, self.cfg["tau"], weights=w_b
                )
                if loss_ioc.item() > 0:
                    opt_ioc.zero_grad(); loss_ioc.backward(); opt_ioc.step()
                    ioc_active = True

            if ioc_active:
                g_IoC = params_before - flat_params(model_ioc)
                return g_CE + lam * g_IoC

        return g_CE


# ---------------------------------------------------------------------------
# SCAFFOLD + IoC client
# ---------------------------------------------------------------------------

class ScaffoldIoCClient(FedIoCClient):
    """
    SCAFFOLD (Karimireddy et al., ICML 2020) with the FedIoC contrastive loss.

    Each client holds a local control variate c_i that tracks the drift between
    local and global gradients.  During local training the raw gradient is
    corrected by (-c_i + c_server) before each optimizer step, keeping local
    updates aligned with the global descent direction.

    Returns (gradient, delta_c) so the server can update the global variate.
    The control variate update uses Option II from the paper:
        delta_c_i = (1 / (K * lr)) * (theta_0 - theta_K) - c_server
    where K is the total number of local gradient steps taken.
    """

    def __init__(self, client_id: int, df, scaler, device: torch.device, cfg: dict):
        super().__init__(client_id, df, scaler, device, cfg)
        # c_i initialised to zero; updated in-place after each round
        self._c_local: torch.Tensor | None = None

    def _zero_variate(self, n_params: int) -> torch.Tensor:
        return torch.zeros(n_params, device=self.device)

    def local_train(                                          # type: ignore[override]
        self,
        global_weights: torch.Tensor,
        current_round: int,
        use_ioc: bool = True,
        c_server: torch.Tensor | None = None,
    ):
        """
        Returns:
            gradient   (theta_0 - theta_K) — same sign convention as FedIoCClient
            delta_c    update to add to the server control variate
        """
        n_params = global_weights.numel()
        if self._c_local is None:
            self._c_local = self._zero_variate(n_params)
        if c_server is None:
            c_server = self._zero_variate(n_params)

        zero_grad = torch.zeros(n_params, device=self.device)
        if len(self.X) == 0:
            return zero_grad, zero_grad

        input_dim = self.X.shape[1]
        lam = self.cfg["lambda_dist"] if (use_ioc and self._iocs) else 0.0
        lr  = self.cfg["lr"]

        # correction vector applied per-step: (c_server - c_local)
        correction = c_server - self._c_local  # shape: (n_params,)

        def _apply_correction(model: MLP) -> None:
            """Subtract (c_local - c_server) from each parameter's gradient."""
            offset = 0
            for p in model.parameters():
                n = p.numel()
                if p.grad is not None:
                    p.grad.data -= correction[offset: offset + n].view_as(p)
                offset += n

        # --- Phase 1: CE with SCAFFOLD correction ---
        model = MLP(input_dim).to(self.device)
        load_params(model, global_weights.clone())
        params_before = flat_params(model).clone()

        opt = torch.optim.Adam(model.parameters(), lr=lr)
        ioc_w = self._ioc_weight_tensor(current_round)
        loader = self._make_loader(self.X, self.y, self.ioc_mask, ioc_w)

        n_steps = 0
        model.train()
        for _ in range(self.cfg["local_epochs"]):
            for xb, yb, _, _ in loader:
                _, logits = model.forward_embed(xb)
                loss = F.cross_entropy(logits, yb, weight=self.class_weights)
                opt.zero_grad()
                loss.backward()
                _apply_correction(model)
                opt.step()
                n_steps += 1

        g_CE = params_before - flat_params(model)

        # --- Phase 2: IoC gradient (additive, from params_before) ---
        if lam > 0 and self.ioc_mask.any():
            model_ioc = MLP(input_dim).to(self.device)
            load_params(model_ioc, params_before.clone())
            opt_ioc = torch.optim.Adam(model_ioc.parameters(), lr=lr)

            model_ioc.train()
            ioc_active = False
            for xb, yb, mask_b, w_b in loader:
                if not mask_b.any():
                    continue
                embed, _ = model_ioc.forward_embed(xb)
                loss_ioc = ioc_contrastive_loss(
                    embed, mask_b, self.cfg["tau"], weights=w_b
                )
                if loss_ioc.item() > 0:
                    opt_ioc.zero_grad()
                    loss_ioc.backward()
                    _apply_correction(model_ioc)
                    opt_ioc.step()
                    ioc_active = True

            if ioc_active:
                g_IoC = params_before - flat_params(model_ioc)
                g_CE = g_CE + lam * g_IoC

        # --- Control variate update (Option II) ---
        # delta_c_i = (1 / (K * lr)) * gradient - c_server
        K = max(n_steps, 1)
        new_c_local = (1.0 / (K * lr)) * g_CE - c_server
        delta_c = new_c_local - self._c_local
        self._c_local = new_c_local.clone()

        return g_CE, delta_c


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

class FedIoCServer:
    def __init__(self, global_model: MLP, cfg: dict):
        self.model = global_model
        self.cfg = cfg

    def detect_campaigns(self, gradients: List[torch.Tensor]) -> np.ndarray:
        """Cosine similarity → distance matrix → agglomerative clustering."""
        G = torch.stack(gradients).cpu().numpy().astype(np.float64)
        norms = np.linalg.norm(G, axis=1, keepdims=True) + 1e-9
        G_norm = G / norms
        sim = G_norm @ G_norm.T
        dist = np.clip(1.0 - sim, 0.0, 2.0)

        mask = ~np.eye(len(sim), dtype=bool)
        top5 = ", ".join(f"{v:.3f}" for v in np.sort(sim[mask])[::-1][:5])

        labels = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="complete",
            distance_threshold=self.cfg["cluster_eps"],
        ).fit_predict(dist)

        print(f"    [server] off-diag top5=[{top5}] "
              f"threshold={self.cfg['cluster_eps']:.2f} "
              f"clusters={len(set(labels))}")
        return labels

    def aggregate(self, global_weights: torch.Tensor,
                  gradients: List[torch.Tensor]) -> torch.Tensor:
        mean_grad = torch.stack(gradients).mean(dim=0)
        return global_weights - self.cfg["server_lr"] * mean_grad

    def step(self, gradients: List[torch.Tensor]) -> Tuple[np.ndarray, torch.Tensor]:
        clusters = self.detect_campaigns(gradients)
        old_weights = flat_params(self.model)
        new_weights = self.aggregate(old_weights, gradients)
        load_params(self.model, new_weights)
        return clusters, new_weights


# ---------------------------------------------------------------------------
# SCAFFOLD server
# ---------------------------------------------------------------------------

class ScaffoldServer(FedIoCServer):
    """
    Extends FedIoCServer with a global control variate c that is broadcast to
    clients each round and updated by averaging client delta_c contributions.
    """

    def __init__(self, global_model: MLP, cfg: dict):
        super().__init__(global_model, cfg)
        self._c_global: torch.Tensor | None = None

    @property
    def c_global(self) -> torch.Tensor:
        if self._c_global is None:
            n = sum(p.numel() for p in self.model.parameters())
            self._c_global = torch.zeros(n, device=next(self.model.parameters()).device)
        return self._c_global

    def step(                                                  # type: ignore[override]
        self,
        gradients: List[torch.Tensor],
        delta_cs: List[torch.Tensor],
    ) -> Tuple[np.ndarray, torch.Tensor]:
        clusters = self.detect_campaigns(gradients)
        old_weights = flat_params(self.model)
        new_weights = self.aggregate(old_weights, gradients)
        load_params(self.model, new_weights)
        # update global control variate: c ← c + (1/n) * Σ delta_c_i
        self._c_global = self.c_global + torch.stack(delta_cs).mean(dim=0)
        return clusters, new_weights
