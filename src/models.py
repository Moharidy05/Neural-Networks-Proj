import torch
import torch.nn as nn


def init_weights(module: nn.Module) -> None:
    # kaiming init for convs and truncated normal for linear layers
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.LayerNorm)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


# squeeze-and-excitation channel attention
class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


# residual block with channel attention
class CustomResSEBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch, reduction=8)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + identity)


# model 1: residual se-cnn with dual pooling
class CustomResidualSE_CNN(nn.Module):
    def __init__(self, num_classes: int = 11):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            CustomResSEBlock(64, 64, stride=1),
            CustomResSEBlock(64, 64, stride=1),
        )
        self.stage2 = nn.Sequential(
            CustomResSEBlock(64, 128, stride=2, dropout=0.05),
            CustomResSEBlock(128, 128, stride=1),
        )
        self.stage3 = nn.Sequential(
            CustomResSEBlock(128, 256, stride=2, dropout=0.10),
            CustomResSEBlock(256, 256, stride=1),
        )
        self.stage4 = nn.Sequential(
            CustomResSEBlock(256, 512, stride=2, dropout=0.15),
            CustomResSEBlock(512, 512, stride=1),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(1024),
            nn.Dropout(0.35),
            nn.Linear(1024, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )
        init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        feat = torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1)
        return self.head(feat)


# parallel 1x1, 3x3, dilated 3x3 (d=2), and avgpool branches with residual skip
class MultiScaleBlock(nn.Module):
    def __init__(self, in_ch: int, branch_ch: int, dropout: float = 0.0):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.GELU(),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.GELU(),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.GELU(),
        )
        self.b_dilated = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.GELU(),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.GELU(),
        )
        self.b_pool = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_ch, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.GELU(),
        )
        out_ch = branch_ch * 4
        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.se = SEBlock(out_ch, reduction=8)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.act = nn.GELU()

        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = torch.cat([self.b1(x), self.b3(x), self.b_dilated(x), self.b_pool(x)], dim=1)
        out = self.se(self.fuse(out))
        out = self.drop(out)
        return self.act(out + identity)


# model 2: multi-scale inception/dilated cnn with residual skips
class MultiScaleInceptionAerialNet(nn.Module):
    def __init__(self, num_classes: int = 11):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.ms1 = MultiScaleBlock(64, 32, dropout=0.05)
        self.down1 = nn.Sequential(
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
        )
        self.ms2 = MultiScaleBlock(192, 64, dropout=0.10)
        self.down2 = nn.Sequential(
            nn.Conv2d(256, 384, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(384),
            nn.GELU(),
        )
        self.ms3 = MultiScaleBlock(384, 128, dropout=0.15)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(1024),
            nn.Dropout(0.35),
            nn.Linear(1024, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )
        init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.down1(self.ms1(x))
        x = self.down2(self.ms2(x))
        x = self.ms3(x)
        feat = torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1)
        return self.classifier(feat)


# pre-activation dense bottleneck layer (4x growth rate)
class DenseLayer(nn.Module):
    def __init__(self, in_ch: int, growth_rate: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, growth_rate * 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(growth_rate * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(growth_rate * 4, growth_rate, kernel_size=3, padding=1, bias=False),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.net(x)], dim=1)


class DenseBlock(nn.Module):
    def __init__(self, in_ch: int, growth_rate: int, num_layers: int, dropout: float = 0.0):
        super().__init__()
        layers = []
        ch = in_ch
        for _ in range(num_layers):
            layers.append(DenseLayer(ch, growth_rate, dropout=dropout))
            ch += growth_rate
        self.block = nn.Sequential(*layers)
        self.out_ch = ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TransitionLayer(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# model 3: dense feature-reuse cnn with (6, 8, 12, 8) blocks
class CustomDenseAerialNet(nn.Module):
    def __init__(self, num_classes: int = 11, growth_rate: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.db1 = DenseBlock(64, growth_rate, num_layers=6, dropout=0.0)
        self.tr1 = TransitionLayer(self.db1.out_ch, self.db1.out_ch // 2)

        self.db2 = DenseBlock(self.db1.out_ch // 2, growth_rate, num_layers=8, dropout=0.05)
        self.tr2 = TransitionLayer(self.db2.out_ch, self.db2.out_ch // 2)

        self.db3 = DenseBlock(self.db2.out_ch // 2, growth_rate, num_layers=12, dropout=0.05)
        self.tr3 = TransitionLayer(self.db3.out_ch, self.db3.out_ch // 2)

        self.db4 = DenseBlock(self.db3.out_ch // 2, growth_rate, num_layers=8, dropout=0.10)
        final_ch = self.db4.out_ch

        self.norm_head = nn.Sequential(
            nn.BatchNorm2d(final_ch),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(final_ch, num_classes),
        )
        init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.tr1(self.db1(x))
        x = self.tr2(self.db2(x))
        x = self.tr3(self.db3(x))
        x = self.db4(x)
        return self.norm_head(x)


# spatial attention using avg and max channel maps
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn


# depthwise-separable convmixer layer with spatial dropout
class ConvMixerLayer(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 7, dropout: float = 0.05):
        super().__init__()
        self.depthwise = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=kernel_size, groups=dim, padding=kernel_size // 2, bias=False),
            nn.GELU(),
            nn.BatchNorm2d(dim),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.GELU(),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.depthwise(x)
        return self.pointwise(x)


# model 4: isotropic convmixer with 3-layer stride-2 stem (32x32) and spatial+se attention
class CustomConvMixerAttentionNet(nn.Module):
    def __init__(self, num_classes: int = 11, dim: int = 384, depth: int = 10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            *[ConvMixerLayer(dim=dim, kernel_size=7, dropout=0.05) for _ in range(depth)]
        )
        self.spatial_attn = SpatialAttention(kernel_size=7)
        self.se = SEBlock(dim, reduction=8)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(dim),
            nn.Dropout(0.3),
            nn.Linear(dim, num_classes),
        )
        init_weights(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.spatial_attn(x)
        x = self.se(x)
        return self.head(x)


def build_model(model_name: str, num_classes: int = 11) -> nn.Module:
    registry = {
        "model1_resse": CustomResidualSE_CNN,
        "model2_multiscale": MultiScaleInceptionAerialNet,
        "model3_densenet": CustomDenseAerialNet,
        "model4_convmixer": CustomConvMixerAttentionNet,
    }
    if model_name not in registry:
        raise ValueError(f"Unknown model_name '{model_name}'. Choose from {list(registry.keys())}")
    return registry[model_name](num_classes=num_classes)
