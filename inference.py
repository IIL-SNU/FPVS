import argparse
import os

import imageio.v2 as imageio
import numpy as np
import torch
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader, Subset

from dataset import FPMDataset
from models import MultiplexedRCAN, StainUNet, load_weights
from utils import normalize, plot_led_patterns, quantize


def parse_args():
    p = argparse.ArgumentParser(description="Virtually stain FPM tiles")
    p.add_argument("--data-dirs", nargs="+", required=True)
    p.add_argument("--recon-weights", required=True)
    p.add_argument("--stain-weights", required=True)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--num-bf", type=int, default=3)
    p.add_argument("--num-df", type=int, default=13)
    p.add_argument("--led-levels", type=int, default=16, help="LED brightness levels")
    p.add_argument("--phase-range-tiles", type=int, nargs=2, metavar=("START", "STOP"),
                   help="tile index range used to set the phase display range (default: all)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def to_uint8(x):
    return (x.cpu().numpy() * 255).astype(np.uint8)


@torch.no_grad()
def main():
    args = parse_args()
    for name in ("stain", "phase", "leds"):
        os.makedirs(os.path.join(args.out_dir, name), exist_ok=True)

    dataset = FPMDataset(args.data_dirs)
    recon = load_weights(MultiplexedRCAN(args.num_bf, args.num_df), args.recon_weights)
    stain = load_weights(StainUNet(), args.stain_weights)
    recon.to(args.device).eval()
    stain.to(args.device).eval()

    recon.led_weights.copy_(quantize(recon.led_weights.clamp(0, 1), args.led_levels))
    for i, weights in enumerate(recon.led_weights):
        pattern = plot_led_patterns(weights, recon.led_list)
        pattern.save(os.path.join(args.out_dir, "leds", f"led_{i:03d}.png"))

    indices = range(*args.phase_range_tiles) if args.phase_range_tiles else range(len(dataset))
    ranges = []
    for image, _ in DataLoader(Subset(dataset, indices), num_workers=args.num_workers):
        phase = recon(image.to(args.device))[:, 0]
        ranges.append((phase.min().item(), phase.max().item()))
    vmin, vmax = np.mean(ranges, axis=0)

    metrics = []
    for i, (image, label) in enumerate(DataLoader(dataset, num_workers=args.num_workers)):
        phase = recon(image.to(args.device))[:, :1]
        rgb = stain(phase)[0].permute(1, 2, 0).clamp(0, 1)
        imageio.imwrite(os.path.join(args.out_dir, "stain", f"stain_{i:03d}.jpg"), to_uint8(rgb))
        imageio.imwrite(os.path.join(args.out_dir, "phase", f"phase_{i:03d}.jpg"),
                        to_uint8(normalize(phase[0, 0], vmin, vmax)))

        phase, label = phase[0, 0].cpu(), label[0, 0]
        a, b = normalize(phase).numpy(), normalize(label).numpy()
        metrics.append((
            -10 * np.log10(np.mean((a - b) ** 2)),
            structural_similarity(a, b, data_range=1.0),
            torch.mean((phase - label) ** 2).item(),
        ))

    psnr, ssim, mse = np.mean(metrics, axis=0)
    print(f"Phase  PSNR: {psnr:.3f}  SSIM: {ssim:.4f}  MSE: {mse:.5f}")
    print(f"Results saved to {args.out_dir}")


if __name__ == "__main__":
    main()
