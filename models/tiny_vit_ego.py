import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

from .tiny_vit import TinyViT


EGO_MLP_HIDDEN_DIM = 64


class TinyViTWithEgo(nn.Module):
    """TinyViT with a late-fusion ego_feature branch.

    Image  [N,3,H,W]  -> TinyViT backbone -> [N, img_dim]
    Ego    [N, ego_dim] -> MLP             -> [N, mlp_dim]
    Concat [N, img_dim + mlp_dim] -> LayerNorm -> Linear -> logits
    """

    def __init__(
        self,
        ego_feature_dim,
        num_classes,
        img_size,
        in_chans,
        embed_dims,
        depths,
        num_heads,
        window_sizes,
        mlp_ratio,
        drop_rate,
        drop_path_rate,
        use_checkpoint,
        mbconv_expand_ratio,
        local_conv_size,
        layer_lr_decay,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.ego_feature_dim = ego_feature_dim
        self.img_embed_dim = embed_dims[-1]

        self.backbone = TinyViT(
            img_size=img_size,
            in_chans=in_chans,
            num_classes=0,
            embed_dims=embed_dims,
            depths=depths,
            num_heads=num_heads,
            window_sizes=window_sizes,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            use_checkpoint=use_checkpoint,
            mbconv_expand_ratio=mbconv_expand_ratio,
            local_conv_size=local_conv_size,
            layer_lr_decay=layer_lr_decay,
        )

        for p in self.backbone.norm_head.parameters():
            p.requires_grad = False

        self.ego_mlp = nn.Sequential(
            nn.BatchNorm1d(ego_feature_dim),
            nn.Linear(ego_feature_dim, EGO_MLP_HIDDEN_DIM),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(EGO_MLP_HIDDEN_DIM),
            nn.Linear(EGO_MLP_HIDDEN_DIM, EGO_MLP_HIDDEN_DIM),
            nn.ReLU(inplace=True),
        )

        fused_dim = self.img_embed_dim + EGO_MLP_HIDDEN_DIM
        self.norm_head = nn.LayerNorm(fused_dim)
        self.head = nn.Linear(fused_dim, num_classes)

        self._init_ego_weights()
        self._set_ego_lr_scale(layer_lr_decay)

    def _init_ego_weights(self):
        for m in self.ego_mlp.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0)
        trunc_normal_(self.head.weight, std=0.02)
        nn.init.constant_(self.head.bias, 0)
        nn.init.constant_(self.norm_head.weight, 1.0)
        nn.init.constant_(self.norm_head.bias, 0)

    def _set_ego_lr_scale(self, layer_lr_decay):
        depth = sum(self.backbone.depths)
        last_lr_scale = layer_lr_decay ** 0

        for p in self.ego_mlp.parameters():
            p.lr_scale = last_lr_scale
        for p in self.norm_head.parameters():
            p.lr_scale = last_lr_scale
        for p in self.head.parameters():
            p.lr_scale = last_lr_scale

        for k, p in self.named_parameters():
            p.param_name = k

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'attention_biases'}

    def forward_features(self, image, ego_feature):
        img_feat = self.backbone.forward_features(image)
        ego_feat = self.ego_mlp(ego_feature)
        return torch.cat([img_feat, ego_feat], dim=1)

    def forward(self, image, ego_feature):
        fused = self.forward_features(image, ego_feature)
        fused = self.norm_head(fused)
        logits = self.head(fused)
        return logits
