import torch
import torch.nn as nn
import torch.nn.functional as F

from torchmil.models.mil_model import MILModel
from torchmil.nn import LazyLinear, get_feat_dim, masked_softmax


class ACMIL(MILModel):

    def __init__(
        self,
        in_shape: tuple = None,
        proj_dim: int = 512,
        att_dim: int = 128,
        n_branches: int = 5,
        n_masked_patch: int = 10,
        mask_drop: float = 0.6,
        div_weight: float = 1.0,
        dropout: float = 0.25,
        gated: bool = False,
        feat_ext: nn.Module = nn.Identity(),
        criterion: nn.Module = nn.BCEWithLogitsLoss(),
    ) -> None:
        """
        Arguments:
            in_shape: Shape of input data expected by the feature extractor (excluding batch dimension).
                If not provided, it will be lazily initialized.
            proj_dim: Dimension of the feature projection layer.
            att_dim: Hidden dimension of the attention MLP in each branch.
            n_branches: Number of attention branches (M). Default: 5.
            n_masked_patch: Number of top-K instances to potentially mask per branch during training (K). Default: 10.
            mask_drop: Probability of applying the top-K mask in a given forward pass (p). Default: 0.6.
            div_weight: Weight of the diversity loss term (lambda). Default: 1.0.
            dropout: Dropout rate applied after the projection layer.
            gated: If True, use gated attention in each branch.
            feat_ext: Feature extractor. Defaults to `nn.Identity()`.
            criterion: Loss function. By default, Binary Cross-Entropy loss from logits.
        """
        super().__init__()

        self.criterion = criterion
        self.feat_ext = feat_ext
        self.n_branches = n_branches
        self.n_masked_patch = n_masked_patch
        self.mask_drop = mask_drop
        self.div_weight = div_weight
        self.gated = gated

        if in_shape is not None:
            feat_dim = get_feat_dim(feat_ext, in_shape)
        else:
            feat_dim = None

        # Shared feature projection
        self.projector = nn.Sequential(
            LazyLinear(feat_dim, proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Per-branch attention MLPs: each maps (proj_dim) -> scalar logit
        # Using ModuleList so each branch has its own parameters
        self.att_v = nn.ModuleList(
            [LazyLinear(proj_dim, att_dim) for _ in range(n_branches)]
        )
        self.att_w = nn.ModuleList(
            [nn.Linear(att_dim, 1, bias=False) for _ in range(n_branches)]
        )

        if gated:
            self.att_u = nn.ModuleList(
                [LazyLinear(proj_dim, att_dim) for _ in range(n_branches)]
            )

        # Per-branch bag classifiers
        self.classifiers = nn.ModuleList(
            [nn.Linear(proj_dim, 1) for _ in range(n_branches)]
        )

    def _attention_logits(
        self, H: torch.Tensor, branch: int
    ) -> torch.Tensor:
        """
        Compute raw (pre-softmax) attention logits for a given branch.

        Arguments:
            H: Projected bag features of shape `(batch_size, bag_size, proj_dim)`.
            branch: Branch index.

        Returns:
            f: Attention logits of shape `(batch_size, bag_size)`.
        """
        A = torch.tanh(self.att_v[branch](H))  # (batch_size, bag_size, att_dim)

        if self.gated:
            G = torch.sigmoid(self.att_u[branch](H))  # (batch_size, bag_size, att_dim)
            A = A * G

        f = self.att_w[branch](A).squeeze(-1)  # (batch_size, bag_size)
        return f

    def _apply_stkim(
        self, f: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply Stochastic Top-K Instance Masking (STKIM) to attention logits.

        During training, masks out the top-`n_masked_patch` instances (by attention logit)
        with probability `mask_drop`, assigning their weight to remaining instances.

        Arguments:
            f: Attention logits of shape `(batch_size, bag_size)`.
            mask: Validity mask of shape `(batch_size, bag_size)`. 1 = valid, 0 = padding.

        Returns:
            f: Masked attention logits of shape `(batch_size, bag_size)`.
        """
        if not self.training or self.n_masked_patch == 0 or self.mask_drop == 0.0:
            return f

        if torch.rand(1).item() >= self.mask_drop:
            return f

        batch_size, bag_size = f.shape
        k = min(self.n_masked_patch, bag_size)

        # Find top-K indices for each bag in the batch
        _, topk_indices = torch.topk(f, k, dim=1)  # (batch_size, k)

        # Build a mask of top-K positions to suppress
        topk_mask = torch.zeros_like(f, dtype=torch.bool)
        topk_mask.scatter_(1, topk_indices, True)

        # Set top-K logits to -inf so they get ~0 weight after softmax
        f = f.masked_fill(topk_mask, float("-1e9"))

        return f

    def forward(
        self,
        X: torch.Tensor,
        mask: torch.Tensor = None,
        return_att: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """
        Forward pass.

        Arguments:
            X: Bag features of shape `(batch_size, bag_size, ...)`.
            mask: Mask of shape `(batch_size, bag_size)`. 1 = valid instance, 0 = padding.
            return_att: If True, also returns the stacked raw attention logits from all branches.

        Returns:
            Y_pred: Bag label logits of shape `(batch_size,)`, averaged over all branches.
            att: Only returned when `return_att=True`. Raw attention logits stacked over branches,
                of shape `(batch_size, bag_size, n_branches)`.
        """
        X = self.feat_ext(X)  # (batch_size, bag_size, feat_dim)
        H = self.projector(X)  # (batch_size, bag_size, proj_dim)

        batch_size, bag_size, _ = H.shape

        if mask is None:
            mask = torch.ones(batch_size, bag_size, device=H.device)

        branch_preds = []
        branch_att_logits = []

        for m in range(self.n_branches):
            # --- Attention logits ---
            f = self._attention_logits(H, m)  # (batch_size, bag_size)

            branch_att_logits.append(f)

            # --- STKIM: optionally suppress top-K instances ---
            f_masked = self._apply_stkim(f, mask)  # (batch_size, bag_size)

            # --- Normalize: apply mask for padding then softmax ---
            f_masked = f_masked.unsqueeze(-1)               # (batch_size, bag_size, 1)
            s = masked_softmax(f_masked, mask)               # (batch_size, bag_size, 1)

            # --- Weighted aggregation ---
            z = torch.bmm(H.transpose(1, 2), s).squeeze(-1) # (batch_size, proj_dim)

            # --- Branch prediction ---
            y_m = self.classifiers[m](z).squeeze(-1)         # (batch_size,)
            branch_preds.append(y_m)

        # Average across branches
        Y_pred = torch.stack(branch_preds, dim=-1).mean(dim=-1)  # (batch_size,)

        if return_att:
            # Stack raw logits: (batch_size, bag_size, n_branches)
            att = torch.stack(branch_att_logits, dim=-1)
            return Y_pred, att
        else:
            return Y_pred

    def _diversity_loss(self, att: torch.Tensor) -> torch.Tensor:
        """
        Compute the diversity loss over branches.

        Applies softmax over the branch dimension for each instance, then computes the
        mean negative entropy. Minimising this term encourages each instance to be
        dominated by a single branch, promoting inter-branch specialisation.

        Arguments:
            att: Raw attention logits of shape `(batch_size, bag_size, n_branches)`.

        Returns:
            div_loss: Scalar diversity loss.
        """
        # att: (batch_size, bag_size, n_branches)
        # softmax over branches (dim=-1) -> distribution over branches per instance
        batch_size, bag_size, _ = att.shape
        div_loss = -torch.sum(
           F.softmax(att, dim=-1) * F.log_softmax(att, dim=-1)
        ) / (self.n_branches * batch_size * bag_size)
        return div_loss

    def compute_loss(
        self,
        Y: torch.Tensor,
        X: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        Compute loss given true bag labels.

        Arguments:
            Y: Bag labels of shape `(batch_size,)`.
            X: Bag features of shape `(batch_size, bag_size, ...)`.
            mask: Mask of shape `(batch_size, bag_size)`.

        Returns:
            Y_pred: Bag label logits of shape `(batch_size,)`.
            loss_dict: Dictionary containing individual loss components:
                - `<criterion_name>`: average classification loss across branches.
                - `DiversityLoss`: diversity regularisation loss.
        """
        X = self.feat_ext(X)  # (batch_size, bag_size, feat_dim)
        H = self.projector(X)  # (batch_size, bag_size, proj_dim)

        batch_size, bag_size, _ = H.shape

        if mask is None:
            mask = torch.ones(batch_size, bag_size, device=H.device)

        branch_preds = []
        branch_att_logits = []

        for m in range(self.n_branches):
            f = self._attention_logits(H, m)  # (batch_size, bag_size)
            branch_att_logits.append(f)

            f_masked = self._apply_stkim(f, mask)
            f_masked = f_masked.unsqueeze(-1)
            s = masked_softmax(f_masked, mask)
            z = torch.bmm(H.transpose(1, 2), s).squeeze(-1)
            y_m = self.classifiers[m](z).squeeze(-1)
            branch_preds.append(y_m)

        # Average classification loss over all branches
        crit_name = self.criterion.__class__.__name__
        cls_loss = torch.stack(
            [self.criterion(y_m.float(), Y.float()) for y_m in branch_preds]
        ).mean()

        # Diversity loss over raw (unmasked) attention logits
        att = torch.stack(branch_att_logits, dim=-1)  # (batch_size, bag_size, n_branches)
        div_loss = self._diversity_loss(att)

        Y_pred = torch.stack(branch_preds, dim=-1).mean(dim=-1)  # (batch_size,)

        return Y_pred, {
            crit_name: cls_loss,
            "DiversityLoss": self.div_weight * div_loss,
        }

    def predict(
        self,
        X: torch.Tensor,
        mask: torch.Tensor = None,
        return_inst_pred: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """
        Predict bag and (optionally) instance labels.

        Arguments:
            X: Bag features of shape `(batch_size, bag_size, ...)`.
            mask: Mask of shape `(batch_size, bag_size)`.
            return_inst_pred: If `True`, also returns instance-level attention scores
                averaged across all branches, which can be used as instance-level predictions.

        Returns:
            Y_pred: Bag label logits of shape `(batch_size,)`.
            att_mean: Only returned when `return_inst_pred=True`. Mean attention logits across
                branches of shape `(batch_size, bag_size)`.
        """
        if return_inst_pred:
            Y_pred, att = self.forward(X, mask, return_att=True)
            att_mean = att.mean(dim=-1)  # (batch_size, bag_size)
            return Y_pred, att_mean
        else:
            return self.forward(X, mask, return_att=False)