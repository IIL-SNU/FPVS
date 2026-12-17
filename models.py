import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_LED = 193


def led_geometry(na=0.135, radius=8, array_size=32, pitch=4, height=80, center=16):
    """Return the (2, N_LED) illumination NA coordinates and the dark-field mask."""
    grid = np.arange(1, array_size + 1) - center
    x, y = np.meshgrid(grid, grid)
    lit = x**2 + y**2 < radius**2
    kx = -np.sin(np.arctan(x[lit] * pitch / height))
    ky = -np.sin(np.arctan(y[lit] * pitch / height))
    return np.array([kx, ky]), np.sqrt(kx**2 + ky**2) > na


def conv3x3(in_channels, out_channels):
    return nn.Conv2d(in_channels, out_channels, 3, padding=1)


class ResidualBlock(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            conv3x3(n_feat, n_feat),
            nn.InstanceNorm2d(n_feat),
            nn.ReLU(inplace=True),
            conv3x3(n_feat, n_feat),
            nn.InstanceNorm2d(n_feat),
        )

    def forward(self, x):
        return x + self.body(x)


class ResidualGroup(nn.Module):
    def __init__(self, n_feat, n_blocks):
        super().__init__()
        self.body = nn.Sequential(
            *[ResidualBlock(n_feat) for _ in range(n_blocks)],
            conv3x3(n_feat, n_feat),
        )

    def forward(self, x):
        return x + self.body(x)


class MultiplexedRCAN(nn.Module):
    """Learned LED multiplexing and phase reconstruction (output channel 0) at 3x resolution."""

    def __init__(self, n_bf=3, n_df=13, n_feat=32, n_groups=4, n_blocks=8):
        super().__init__()
        self.led_list, dark_field = led_geometry()
        dark_field = torch.from_numpy(dark_field)
        mask = torch.cat([(~dark_field).repeat(n_bf, 1), dark_field.repeat(n_df, 1)]).float()
        self.register_buffer("mask_led", mask, persistent=False)

        self.led_weights = nn.Parameter(torch.zeros(n_bf + n_df, N_LED))

        self.head = nn.Sequential(conv3x3(n_bf + n_df, n_feat))
        self.body = nn.Sequential(
            *[ResidualGroup(n_feat, n_blocks) for _ in range(n_groups)],
            conv3x3(n_feat, n_feat),
        )
        self.tail = nn.Sequential(
            nn.Sequential(conv3x3(n_feat, 9 * n_feat), nn.PixelShuffle(3)),
            conv3x3(n_feat, 2),
        )

    def multiplex(self, x):
        weights = self.led_weights.clamp(0, 1) * self.mask_led
        return torch.einsum("ml,blhw->bmhw", weights, x)

    def forward(self, x):
        x = self.multiplex(x)
        x = x / x.amax(dim=(-2, -1), keepdim=True)
        x = self.head(x)
        return self.tail(x + self.body(x))


class ConvBnRelu2d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-4)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)), inplace=True)


class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.encode = nn.Sequential(
            ConvBnRelu2d(in_channels, out_channels),
            ConvBnRelu2d(out_channels, out_channels),
        )

    def forward(self, x):
        x = self.encode(x)
        return x, F.max_pool2d(x, 2)


class Decoder(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.decode = nn.Sequential(
            ConvBnRelu2d(in_channels + skip_channels, out_channels),
            ConvBnRelu2d(out_channels, out_channels),
            ConvBnRelu2d(out_channels, out_channels),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.decode(torch.cat([x, skip], dim=1))


class StainUNet(nn.Module):
    """Phase-to-stain U-Net."""

    def __init__(self):
        super().__init__()
        self.down1 = Encoder(1, 32)
        self.down2 = Encoder(32, 64)
        self.down3 = Encoder(64, 128)
        self.down4 = Encoder(128, 256)
        self.down5 = Encoder(256, 512)
        self.center = nn.Sequential(ConvBnRelu2d(512, 512))
        self.up5 = Decoder(512, 512, 256)
        self.up4 = Decoder(256, 256, 128)
        self.up3 = Decoder(128, 128, 64)
        self.up2 = Decoder(64, 64, 32)
        self.up1 = Decoder(32, 32, 24)
        self.classify = nn.Conv2d(24, 3, 1)

    def forward(self, x):
        skips = []
        for down in (self.down1, self.down2, self.down3, self.down4, self.down5):
            skip, x = down(x)
            skips.append(skip)
        x = self.center(x)
        for up in (self.up5, self.up4, self.up3, self.up2, self.up1):
            x = up(x, skips.pop())
        return self.classify(x)


def load_weights(model, path):
    """Load a checkpoint, ignoring the unused layers stored in earlier checkpoints."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if not k.startswith(("fc.", "mlp."))}
    model.load_state_dict(state)
    return model
