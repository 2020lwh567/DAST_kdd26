from torch import nn

from model.orm_3window import ThreeWindowORMModel


class ORMModelFor5minStream(ThreeWindowORMModel):
    def __init__(
        self,
        field_dims,
        embed_dim=8,
        bottom_dim=48,
        backbone: str = "MLP",
        main_windows=(300, 1800, 5400),
    ):
        super().__init__(
            field_dims=field_dims,
            embed_dim=embed_dim,
            bottom_dim=bottom_dim,
            backbone=backbone,
            main_windows=main_windows,
        )
        for key in self.window_keys[1:]:
            self.orm_heads[key].requires_grad_(False)

    def compute_loss(self, x, y, window_ids):
        logits = self._forward_logits(x)
        pred = self._combine_pred(*logits)
        device = x.device
        logit_w = logits[0]
        y_w = y.view(-1, 1)
        thresholds = self._get_thresholds(self.first_window_id).view(1, -1).to(device)
        weights = self._get_weights(self.first_window_id).view(1, -1).to(device)
        label = (y_w >= thresholds).float()
        bce = nn.BCEWithLogitsLoss(reduction="none")
        loss = bce(logit_w, label) * weights
        loss = loss.sum(dim=1)
        return loss.mean(), pred
