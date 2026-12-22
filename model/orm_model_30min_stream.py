from torch import nn

from model.orm_3window import ThreeWindowORMModel


class ORMModelFor30minStream(ThreeWindowORMModel):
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
        self.metric_first_window_id = self.second_window_id
        for key in self.window_keys[2:]:
            self.orm_heads[key].requires_grad_(False)

    def compute_loss(self, x, y, window_ids):
        logits = self._forward_logits(x)
        pred = self._combine_pred(*logits)
        logit_first, logit_second = logits[:2]
        device = x.device
        y_w = y.view(-1, 1)
        bce = nn.BCEWithLogitsLoss(reduction="none")

        thresholds_first = self._get_thresholds(self.main_windows[0]).view(1, -1).to(device)
        weights_first = self._get_weights(self.main_windows[0]).view(1, -1).to(device)
        label_first = (y_w >= thresholds_first).float()
        loss_first = bce(logit_first, label_first) * weights_first
        loss_first = loss_first.sum(dim=1)

        thresholds_second = self._get_thresholds(self.main_windows[1]).view(1, -1).to(device)
        weights_second = self._get_weights(self.main_windows[1]).view(1, -1).to(device)
        label_second = (y_w >= thresholds_second).float()
        loss_second = bce(logit_second, label_second) * weights_second
        loss_second = loss_second.sum(dim=1)

        loss = loss_first + loss_second
        return loss.mean(), pred
