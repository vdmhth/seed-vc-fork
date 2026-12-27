"""Zero-shot singing voice conversion of many pairs with the models loaded once.

Same computation as `inference.py --f0-condition True --auto-f0-adjust False --length-adjust 1.0`. Features of a
source or reference clip are kept, so a clip used in several pairs, or with several checkpoints, is encoded once.

    vc = BatchConverter(config, checkpoint)
    audio, sr = vc.convert("source.wav", "reference.wav", semitones=3, seed=0)
    vc.load_weights(other_checkpoint)
"""
from types import SimpleNamespace

import librosa
import numpy as np
import torch
import torchaudio

import inference
import modules.flow_matching
from modules.commons import load_checkpoint

MAX_SECONDS = 30  # Whisper window; inference.py splits longer sources, which is not supported here
MAX_REF_SECONDS = 25  # inference.py cuts the reference here
OVERLAP_FRAMES = 16


class BatchConverter:
    def __init__(self, config, checkpoint, diffusion_steps=30, cfg_rate=0.7, fp16=None):
        self.device = inference.device
        self.fp16 = self.device.type == 'cuda' if fp16 is None else fp16
        self.steps, self.cfg_rate = diffusion_steps, cfg_rate
        modules.flow_matching.tqdm = lambda steps: steps  # one progress bar per pair is too much
        self.model, self.semantic_fn, self.f0_fn, self.vocoder, self.campplus, self.mel_fn, mel_args = \
            inference.load_models(SimpleNamespace(
                fp16=self.fp16, f0_condition=True, checkpoint=str(checkpoint), config=str(config)))
        self.sr, self.hop = mel_args['sampling_rate'], mel_args['hop_size']
        self.sources, self.references = {}, {}
        self.load_weights(checkpoint)

    def load_weights(self, checkpoint):
        net = torch.load(checkpoint, map_location='cpu')['net']
        absent = [f'{key}.{name}' for key in self.model for name, p in self.model[key].named_parameters()
                  if getattr(net[key].get(name, net[key].get('module.' + name)), 'shape', None) != p.shape]
        if absent:
            raise RuntimeError(f"{len(absent)} weights missing from {checkpoint}: {absent[:5]}")
        load_checkpoint(self.model, None, str(checkpoint), load_only_params=True, ignore_modules=[], is_distributed=False)

    def _encode(self, path, max_seconds=None):
        audio = librosa.load(path, sr=self.sr)[0]
        if max_seconds:
            audio = audio[:self.sr * max_seconds]
        audio = torch.tensor(audio).unsqueeze(0).float().to(self.device)
        audio_16k = torchaudio.functional.resample(audio, self.sr, 16000)
        if audio_16k.size(-1) > 16000 * MAX_SECONDS:
            raise ValueError(f"{path} is longer than {MAX_SECONDS} s, use inference.py")
        f0 = torch.from_numpy(self.f0_fn(audio_16k[0], thred=0.03)).to(self.device)[None]
        return SimpleNamespace(content=self.semantic_fn(audio_16k), f0=f0, mel=self.mel_fn(audio), audio_16k=audio_16k)

    def _source(self, path):
        if path not in self.sources:
            x = self._encode(path)
            self.sources[path] = SimpleNamespace(content=x.content, f0=x.f0, frames=x.mel.size(2))
        return self.sources[path]

    def _reference(self, path):
        if path not in self.references:
            x = self._encode(path, MAX_REF_SECONDS)
            fbank = torchaudio.compliance.kaldi.fbank(x.audio_16k, num_mel_bins=80, dither=0, sample_frequency=16000)
            fbank = fbank - fbank.mean(dim=0, keepdim=True)
            self.references[path] = SimpleNamespace(
                content=x.content, f0=x.f0, mel=x.mel, style=self.campplus(fbank.unsqueeze(0)))
        return self.references[path]

    def _condition(self, content, f0, frames):
        lengths = torch.LongTensor([frames]).to(self.device)
        return self.model.length_regulator(content, ylens=lengths, n_quantizers=3, f0=f0)[0]

    @torch.no_grad()
    def convert(self, source, reference, semitones=0, seed=None):
        """Returns mono float32 audio and its sample rate."""
        src, ref = self._source(str(source)), self._reference(str(reference))
        f0 = torch.exp(torch.log(src.f0 + 1e-5))
        voiced = src.f0 > 1
        f0[voiced] = f0[voiced] * 2 ** (semitones / 12)
        cond = self._condition(src.content, f0, src.frames)
        prompt = self._condition(ref.content, ref.f0, ref.mel.size(2))
        if seed is not None:
            torch.manual_seed(seed)

        # reference + source share a 30 s window; a longer source is generated in overlapping chunks
        window = self.sr // self.hop * 30 - ref.mel.size(2)
        overlap = OVERLAP_FRAMES * self.hop
        start, tail, pieces = 0, None, []
        while True:
            last = start + window >= cond.size(1)
            full = torch.cat([prompt, cond[:, start:start + window]], dim=1)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16 if self.fp16 else torch.float32):
                mel = self.model.cfm.inference(
                    full, torch.LongTensor([full.size(1)]).to(self.device), ref.mel, ref.style, None, self.steps,
                    inference_cfg_rate=self.cfg_rate)[:, :, ref.mel.size(2):]
            wave = self.vocoder(mel.float()).squeeze().cpu().numpy()
            head = wave if last else wave[:-overlap]
            pieces.append(head if tail is None else inference.crossfade(tail, head, overlap))
            if last:
                return np.concatenate(pieces).astype(np.float32), self.sr
            tail = wave[-overlap:]
            start += mel.size(2) - OVERLAP_FRAMES
