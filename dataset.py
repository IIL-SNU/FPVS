import glob
import os

import numpy as np
import scipy.io
import torch
from natsort import natsorted
from torch.utils.data import Dataset


class FPMDataset(Dataset):
    """Loads .mat tiles as (raw images, reference phase).

    raw images: (193, 200, 200), phase: (1, 600, 600)
    """

    def __init__(self, dirs):
        self.files = []
        for d in dirs:
            self.files += natsorted(glob.glob(os.path.join(glob.escape(d), "*.mat")))
        if not self.files:
            raise FileNotFoundError(f"No .mat files found in {dirs}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        mat = scipy.io.loadmat(self.files[index], variable_names=["data", "obj"])
        image = torch.from_numpy(mat["data"].astype(np.float32)).permute(2, 0, 1)
        phase = torch.from_numpy(mat["obj"][:, :, 4].astype(np.float32))[None]
        return image / image.max(), phase
