import os
import random
from concurrent.futures import ThreadPoolExecutor

import librosa
import numpy as np
import torch

from modules.audio import mel_spectrogram

duration_setting = {
    "min": 1.0,
    "max": 30.0,
}
AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus")


def read_filelist(filelist, data_path):
    """One path per line, absolute or relative to data_path. Every file must exist."""
    with open(filelist, encoding="utf-8") as f:
        files = [os.path.join(data_path or "", line.strip()) for line in f if line.strip()]
    # stat calls are slow on network drives, one after another they take minutes for 20k+ files
    with ThreadPoolExecutor(32) as pool:
        missing = [p for p, ok in zip(files, pool.map(os.path.isfile, files)) if not ok]
    if missing:
        raise FileNotFoundError(f"{len(missing)}/{len(files)} files of {filelist} not found, e.g. {missing[:3]}")
    if len(set(files)) != len(files):
        raise ValueError(f"{filelist} has duplicate lines")
    return files


class FT_Dataset(torch.utils.data.Dataset):
    """Clips of any sample rate; librosa resamples them to `sr` on load.

    With strict=True (used with filelists) an unreadable or out-of-range clip stops the run
    instead of being silently replaced by a random one."""

    def __init__(self, data_path, spect_params, sr=22050, batch_size=1, filelist=None, strict=False):
        if filelist:
            self.data = read_filelist(filelist, data_path)
        else:
            self.data = []
            for root, _, files in os.walk(data_path):
                self.data += [os.path.join(root, f) for f in files if f.endswith(AUDIO_EXT)]
            self.data.sort()
        self.strict = strict
        self.sr = sr
        self.mel_fn_args = {
            "n_fft": spect_params['n_fft'],
            "win_size": spect_params.get('win_length', spect_params.get('win_size', 1024)),
            "hop_size": spect_params.get('hop_length', spect_params.get('hop_size', 256)),
            "num_mels": spect_params.get('n_mels', spect_params.get('num_mels', 80)),
            "sampling_rate": sr,
            "fmin": spect_params['fmin'],
            "fmax": None if spect_params['fmax'] == "None" else spect_params['fmax'],
            "center": False
        }

        assert len(self.data) != 0
        if not strict:
            while len(self.data) < batch_size:
                self.data += self.data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        wav_path = self.data[idx % len(self.data)]
        try:
            speech, _ = librosa.load(wav_path, sr=self.sr)
        except Exception as e:
            if self.strict:
                raise RuntimeError(f"cannot read {wav_path}") from e
            print(f"Failed to load wav file with error {e}")
            return self[random.randrange(len(self))]
        if not self.sr * duration_setting["min"] <= len(speech) <= self.sr * duration_setting["max"]:
            if self.strict:
                raise ValueError(f"{wav_path} is {len(speech) / self.sr:.2f} s, outside {duration_setting}")
            print(f"Audio {wav_path} is too short or too long, skipping")
            return self[random.randrange(len(self))]

        wave = torch.from_numpy(speech).float()
        mel = mel_spectrogram(wave.unsqueeze(0), **self.mel_fn_args).squeeze(0)
        return wave, mel


class ResumableSampler(torch.utils.data.Sampler):
    """Shuffles with seed + epoch, and can start inside an epoch after a resume."""

    def __init__(self, n, seed):
        self.n, self.seed, self.epoch, self.skip = n, seed, 0, 0

    def set_position(self, epoch, skip=0):
        self.epoch, self.skip = epoch, skip

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(self.n, generator=g).tolist()[self.skip:])

    def __len__(self):
        return self.n - self.skip


def build_ft_dataloader(data_path, spect_params, sr, batch_size=1, num_workers=0, filelist=None,
                        seed=None, shuffle=True):
    dataset = FT_Dataset(data_path, spect_params, sr, batch_size, filelist, strict=filelist is not None)
    sampler = ResumableSampler(len(dataset), seed) if shuffle and seed is not None else None
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=torch.cuda.is_available(),
        prefetch_factor=4 if num_workers else None,
    )


def collate(batch):
    batch_size = len(batch)

    # sort by mel length
    lengths = [b[1].shape[1] for b in batch]
    batch_indexes = np.argsort(lengths)[::-1]
    batch = [batch[bid] for bid in batch_indexes]

    nmels = batch[0][1].size(0)
    max_mel_length = max([b[1].shape[1] for b in batch])
    max_wave_length = max([b[0].size(0) for b in batch])

    mels = torch.zeros((batch_size, nmels, max_mel_length)).float() - 10
    waves = torch.zeros((batch_size, max_wave_length)).float()

    mel_lengths = torch.zeros(batch_size).long()
    wave_lengths = torch.zeros(batch_size).long()

    for bid, (wave, mel) in enumerate(batch):
        mel_size = mel.size(1)
        mels[bid, :, :mel_size] = mel
        waves[bid, : wave.size(0)] = wave
        mel_lengths[bid] = mel_size
        wave_lengths[bid] = wave.size(0)

    return waves, mels, wave_lengths, mel_lengths
