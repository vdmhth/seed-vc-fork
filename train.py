import os
import sys
os.environ['HF_HUB_CACHE'] = './checkpoints/hf_cache'
import torch
import torch.multiprocessing as mp
import yaml
import argparse
import csv
import hashlib
import json
import time
import torchaudio
import torchaudio.compliance.kaldi as kaldi
import shutil

from modules.commons import recursive_munch, build_model, load_checkpoint
from optimizers import build_optimizer
from data.ft_dataset import build_ft_dataloader
from hf_utils import load_custom_model_from_hf, model_name_or_dir


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_atomic(state, path):
    """A stop in the middle of a save must not destroy the previous file."""
    torch.save(state, path + '.tmp')
    os.replace(path + '.tmp', path)


class Trainer:
    def __init__(self,
                 config_path,
                 pretrained_ckpt_path,
                 data_dir,
                 run_name,
                 batch_size=0,
                 num_workers=0,
                 steps=1000,
                 save_interval=500,
                 max_epochs=1000,
                 device="cuda:0",
                 filelist=None,
                 val_filelists=(),
                 val_interval=0,
                 milestones=0,
                 lr=1e-5,
                 seed=1806,
                 log_dir=None,
                 time_limit_min=0.0,
                 ):
        self.start_time = time.time()
        self.time_limit = time_limit_min * 60
        self.seed = seed
        self.milestones = milestones
        self.val_interval = val_interval
        self.device = device
        config = yaml.safe_load(open(config_path))
        self.log_dir = os.path.join(log_dir or config['log_dir'], run_name)
        os.makedirs(self.log_dir, exist_ok=True)
        # copy config file to log dir
        shutil.copyfile(config_path, os.path.join(self.log_dir, os.path.basename(config_path)))
        batch_size = config.get('batch_size', 10) if batch_size == 0 else batch_size
        self.max_steps = steps

        self.n_epochs = max_epochs
        self.log_interval = config.get('log_interval', 10)
        self.save_interval = save_interval

        self.sr = config['preprocess_params'].get('sr', 22050)
        self.hop_length = config['preprocess_params']['spect_params'].get('hop_length', 256)
        self.win_length = config['preprocess_params']['spect_params'].get('win_length', 1024)
        self.n_fft = config['preprocess_params']['spect_params'].get('n_fft', 1024)
        preprocess_params = config['preprocess_params']

        self.train_dataloader = build_ft_dataloader(
            data_dir,
            preprocess_params['spect_params'],
            self.sr,
            batch_size=batch_size,
            num_workers=num_workers,
            filelist=filelist,
            seed=seed,
        )
        self.batch_size = batch_size
        self.val_dataloaders = {
            os.path.splitext(os.path.basename(path))[0]: build_ft_dataloader(
                data_dir, preprocess_params['spect_params'], self.sr, batch_size=batch_size,
                num_workers=num_workers, filelist=path, shuffle=False)
            for path in val_filelists
        }
        self.f0_condition = config['model_params']['DiT'].get('f0_condition', False)
        self.build_sv_model(device, config)
        self.build_semantic_fn(device, config)
        if self.f0_condition:
            self.build_f0_fn(device, config)
        self.build_converter(device, config)
        self.build_vocoder(device, config)

        scheduler_params = {
            "warmup_steps": 0,
            "base_lr": lr,
        }

        self.ema_loss = None
        self.model_params = recursive_munch(config['model_params'])
        self.model = build_model(self.model_params, stage='DiT')

        _ = [self.model[key].to(device) for key in self.model]
        self.model.cfm.estimator.setup_caches(max_batch_size=batch_size, max_seq_length=8192)

        # initialize optimizers after preparing models for compatibility with FSDP
        self.optimizer = build_optimizer({key: self.model[key] for key in self.model},
                                         lr=float(scheduler_params['base_lr']))

        self.epoch, self.iters, self.batches_done = 0, 0, 0
        self.last_path = os.path.join(self.log_dir, 'last.pth')
        settings = {
            'batch_size': batch_size, 'lr': lr, 'seed': seed, 'clips': len(self.train_dataloader.dataset),
            'filelist_sha256': file_sha256(filelist) if filelist else None,
        }
        if os.path.exists(self.last_path):
            self.resume(settings)
        else:
            if pretrained_ckpt_path is None and config.get('pretrained_model', ''):
                pretrained_ckpt_path = load_custom_model_from_hf("Plachta/Seed-VC", config['pretrained_model'], None)
            if pretrained_ckpt_path is None:
                print("No pretrained checkpoint, training from scratch.")
            else:
                self.load_pretrained(pretrained_ckpt_path)
            with open(os.path.join(self.log_dir, 'settings.json'), 'w') as f:
                json.dump({**settings, 'pretrained': pretrained_ckpt_path, 'max_steps': steps}, f, indent=1)
        self.settings = settings

    def load_pretrained(self, path):
        assert os.path.exists(path), f"Pretrained checkpoint {path} not found"
        # load_checkpoint() uses strict=False, so check first that every weight is really in the file
        net = torch.load(path, map_location='cpu')['net']
        absent = [f'{key}.{name}' for key in self.model for name, param in self.model[key].named_parameters()
                  if getattr(net[key].get(name, net[key].get('module.' + name)), 'shape', None) != param.shape]
        if absent:
            raise RuntimeError(f"{len(absent)} weights missing from {path}: {absent[:5]}")
        load_checkpoint(self.model, self.optimizer, path, load_only_params=True, ignore_modules=[],
                        is_distributed=False)
        print(f"Loaded pretrained checkpoint {path}")

    def resume(self, settings):
        state = torch.load(self.last_path, map_location='cpu')
        changed = {k: (state['settings'].get(k), v) for k, v in settings.items() if state['settings'].get(k) != v}
        if changed:
            raise ValueError(f"{self.last_path} was trained with other settings (saved, now): {changed}")
        for key in self.model:
            self.model[key].load_state_dict(state['net'][key])
        for key, value in state['optimizer']:
            self.optimizer.optimizers[key].load_state_dict(value)
        for key, value in state['scheduler']:
            self.optimizer.schedulers[key].load_state_dict(value)
        self.epoch, self.iters, self.batches_done = state['epoch'], state['iters'], state['batches_done']
        self.ema_loss = state['ema_loss']
        print(f"Resumed {self.last_path} at step {self.iters}, epoch {self.epoch}, batch {self.batches_done}")

    def build_sv_model(self, device, config):
        from modules.campplus.DTDNN import CAMPPlus
        self.campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
        campplus_sd_path = load_custom_model_from_hf("funasr/campplus", "campplus_cn_common.bin", config_filename=None)
        campplus_sd = torch.load(campplus_sd_path, map_location='cpu')
        self.campplus_model.load_state_dict(campplus_sd)
        self.campplus_model.eval()
        self.campplus_model.to(device)
        self.sv_fn = self.campplus_model

    def build_f0_fn(self, device, config):
        from modules.rmvpe import RMVPE
        model_path = load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", None)
        self.rmvpe = RMVPE(model_path, is_half=False, device=device)
        self.f0_fn = self.rmvpe

    def build_converter(self, device, config):
        from modules.openvoice.api import ToneColorConverter
        ckpt_converter, config_converter = load_custom_model_from_hf("myshell-ai/OpenVoiceV2", "converter/checkpoint.pth", "converter/config.json")
        self.tone_color_converter = ToneColorConverter(config_converter, device=device)
        self.tone_color_converter.load_ckpt(ckpt_converter)
        self.tone_color_converter.model.eval()
        se_db_path = load_custom_model_from_hf("Plachta/Seed-VC", "se_db.pt", None)
        self.se_db = torch.load(se_db_path, map_location='cpu')

    def build_vocoder(self, device, config):
        vocoder_type = config['model_params']['vocoder']['type']
        vocoder_name = config['model_params']['vocoder'].get('name', None)
        if vocoder_type == 'bigvgan':
            from modules.bigvgan import bigvgan
            self.bigvgan_model = bigvgan.BigVGAN.from_pretrained(model_name_or_dir(vocoder_name), use_cuda_kernel=False)
            self.bigvgan_model.remove_weight_norm()
            self.bigvgan_model = self.bigvgan_model.eval().to(device)
            vocoder_fn = self.bigvgan_model
        elif vocoder_type == 'hifigan':
            from modules.hifigan.generator import HiFTGenerator
            from modules.hifigan.f0_predictor import ConvRNNF0Predictor
            hift_config = yaml.safe_load(open('configs/hifigan.yml', 'r'))
            hift_path = load_custom_model_from_hf("FunAudioLLM/CosyVoice-300M", 'hift.pt', None)
            self.hift_gen = HiFTGenerator(**hift_config['hift'],
                                          f0_predictor=ConvRNNF0Predictor(**hift_config['f0_predictor']))
            self.hift_gen.load_state_dict(torch.load(hift_path, map_location='cpu'))
            self.hift_gen.eval()
            self.hift_gen.to(device)
            vocoder_fn = self.hift_gen
        else:
            raise ValueError(f"Unsupported vocoder type: {vocoder_type}")
        self.vocoder_fn = vocoder_fn

    def build_semantic_fn(self, device, config):
        speech_tokenizer_type = config['model_params']['speech_tokenizer'].get('type', 'cosyvoice')
        if speech_tokenizer_type == 'whisper':
            from transformers import AutoFeatureExtractor, WhisperModel
            whisper_model_name = model_name_or_dir(config['model_params']['speech_tokenizer']['name'])
            self.whisper_model = WhisperModel.from_pretrained(whisper_model_name).to(device)
            self.whisper_feature_extractor = AutoFeatureExtractor.from_pretrained(whisper_model_name)
            # remove decoder to save memory
            del self.whisper_model.decoder

            def semantic_fn(waves_16k):
                ori_inputs = self.whisper_feature_extractor(
                    [w16k.cpu().numpy() for w16k in waves_16k],
                    return_tensors="pt",
                    return_attention_mask=True,
                    sampling_rate=16000,
                    device=device,
                )
                ori_input_features = self.whisper_model._mask_input_features(
                    ori_inputs.input_features, attention_mask=ori_inputs.attention_mask
                ).to(device)
                with torch.no_grad():
                    ori_outputs = self.whisper_model.encoder(
                        ori_input_features.to(self.whisper_model.encoder.dtype),
                        head_mask=None,
                        output_attentions=False,
                        output_hidden_states=False,
                        return_dict=True,
                    )
                S_ori = ori_outputs.last_hidden_state.to(torch.float32)
                S_ori = S_ori[:, :waves_16k.size(-1) // 320 + 1]
                return S_ori

        elif speech_tokenizer_type == 'xlsr':
            from transformers import (
                Wav2Vec2FeatureExtractor,
                Wav2Vec2Model,
            )
            model_name = config['model_params']['speech_tokenizer']['name']
            output_layer = config['model_params']['speech_tokenizer']['output_layer']
            self.wav2vec_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
            self.wav2vec_model = Wav2Vec2Model.from_pretrained(model_name)
            self.wav2vec_model.encoder.layers = self.wav2vec_model.encoder.layers[:output_layer]
            self.wav2vec_model = self.wav2vec_model.to(device)
            self.wav2vec_model = self.wav2vec_model.eval()
            self.wav2vec_model = self.wav2vec_model.half()

            def semantic_fn(waves_16k):
                ori_waves_16k_input_list = [waves_16k[bib].cpu().numpy() for bib in range(len(waves_16k))]
                ori_inputs = self.wav2vec_feature_extractor(
                    ori_waves_16k_input_list,
                    return_tensors="pt",
                    return_attention_mask=True,
                    padding=True,
                    sampling_rate=16000
                ).to(device)
                with torch.no_grad():
                    ori_outputs = self.wav2vec_model(
                        ori_inputs.input_values.half(),
                    )
                S_ori = ori_outputs.last_hidden_state.float()
                return S_ori
        else:
            raise ValueError(f"Unsupported speech tokenizer type: {speech_tokenizer_type}")
        self.semantic_fn = semantic_fn

    def compute_loss(self, batch):
        waves, mels, wave_lengths, mel_input_length = batch

        B = waves.size(0)
        target_size = mels.size(2)
        target = mels
        target_lengths = mel_input_length

        # get speaker embedding
        if self.sr != 22050:
            waves_22k = torchaudio.functional.resample(waves, self.sr, 22050)
            wave_lengths_22k = (wave_lengths.float() * 22050 / self.sr).long()
        else:
            waves_22k = waves
            wave_lengths_22k = wave_lengths
        se_batch = self.tone_color_converter.extract_se(waves_22k, wave_lengths_22k)

        ref_se_idx = torch.randint(0, len(self.se_db), (B,))
        ref_se = self.se_db[ref_se_idx].to(self.device)

        # convert
        converted_waves_22k = self.tone_color_converter.convert(
            waves_22k, wave_lengths_22k, se_batch, ref_se
        ).squeeze(1)

        if self.sr != 22050:
            converted_waves = torchaudio.functional.resample(converted_waves_22k, 22050, self.sr)
        else:
            converted_waves = converted_waves_22k

        waves_16k = torchaudio.functional.resample(waves, self.sr, 16000)
        wave_lengths_16k = (wave_lengths.float() * 16000 / self.sr).long()
        converted_waves_16k = torchaudio.functional.resample(converted_waves, self.sr, 16000)

        # extract S_alt (perturbed speech tokens)
        S_ori = self.semantic_fn(waves_16k)
        S_alt = self.semantic_fn(converted_waves_16k)

        if self.f0_condition:
            F0_ori = self.rmvpe.infer_from_audio_batch(waves_16k)
        else:
            F0_ori = None

        # interpolate speech token to match acoustic feature length
        alt_cond, _, alt_codes, alt_commitment_loss, alt_codebook_loss = (
            self.model.length_regulator(S_alt, ylens=target_lengths, f0=F0_ori)
        )
        ori_cond, _, ori_codes, ori_commitment_loss, ori_codebook_loss = (
            self.model.length_regulator(S_ori, ylens=target_lengths, f0=F0_ori)
        )
        if alt_commitment_loss is None:
            alt_commitment_loss = 0
            alt_codebook_loss = 0
            ori_commitment_loss = 0
            ori_codebook_loss = 0

        # randomly set a length as prompt
        prompt_len_max = target_lengths - 1
        prompt_len = (torch.rand([B], device=alt_cond.device) * prompt_len_max).floor().long()
        prompt_len[torch.rand([B], device=alt_cond.device) < 0.1] = 0

        # for prompt cond token, use ori_cond instead of alt_cond
        cond = alt_cond.clone()
        for bib in range(B):
            cond[bib, :prompt_len[bib]] = ori_cond[bib, :prompt_len[bib]]

        # diffusion target
        common_min_len = min(target_size, cond.size(1))
        target = target[:, :, :common_min_len]
        cond = cond[:, :common_min_len]
        target_lengths = torch.clamp(target_lengths, max=common_min_len)
        x = target

        # style vectors are extracted from the prompt only
        feat_list = []
        for bib in range(B):
            feat = kaldi.fbank(
                waves_16k[bib:bib + 1, :wave_lengths_16k[bib]],
                num_mel_bins=80,
                dither=0,
                sample_frequency=16000
            )
            feat = feat - feat.mean(dim=0, keepdim=True)
            feat_list.append(feat)
        y_list = []
        with torch.no_grad():
            for feat in feat_list:
                y = self.sv_fn(feat.unsqueeze(0))
                y_list.append(y)
        y = torch.cat(y_list, dim=0)

        loss, _ = self.model.cfm(x, target_lengths, prompt_len, cond, y)

        loss_total = (
            loss +
            (alt_commitment_loss + ori_commitment_loss) * 0.05 +
            (ori_codebook_loss + alt_codebook_loss) * 0.15
        )
        return loss, loss_total

    def train_one_step(self, batch):
        loss, loss_total = self.compute_loss(batch)

        self.optimizer.zero_grad()
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(self.model.cfm.parameters(), 10.0)
        torch.nn.utils.clip_grad_norm_(self.model.length_regulator.parameters(), 10.0)
        self.optimizer.step('cfm')
        self.optimizer.step('length_regulator')
        self.optimizer.scheduler(key='cfm')
        self.optimizer.scheduler(key='length_regulator')

        return loss.detach().item()

    @torch.no_grad()
    def validate(self):
        """Loss on fixed clips with fixed noise, so values are comparable between steps."""
        _ = [self.model[key].eval() for key in self.model]
        row = {'step': self.iters}
        with torch.random.fork_rng(devices=[self.device] if 'cuda' in self.device else []):
            for name, loader in self.val_dataloaders.items():
                total, count = 0.0, 0
                for i, batch in enumerate(loader):
                    torch.manual_seed(self.seed + i)
                    batch = [b.to(self.device) for b in batch]
                    total += self.compute_loss(batch)[0].item() * len(batch[0])
                    count += len(batch[0])
                row[name] = total / count
        _ = [self.model[key].train() for key in self.model]
        print('validation', row)
        self.write_row('val_loss.csv', row)

    def write_row(self, name, row):
        path = os.path.join(self.log_dir, name)
        new = not os.path.exists(path)
        with open(path, 'a', newline='') as f:
            writer = csv.DictWriter(f, list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)

    def save_last(self):
        """Everything needed to continue. One file, overwritten each time."""
        save_atomic({
            'net': {key: self.model[key].state_dict() for key in self.model},
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.optimizer.scheduler_state_dict(),
            'iters': self.iters,
            'epoch': self.epoch,
            'batches_done': self.batches_done,
            'ema_loss': self.ema_loss,
            'settings': self.settings,
        }, self.last_path)
        print(f"Saved {self.last_path} at step {self.iters}")

    def save_weights(self, name):
        """Weights only, enough for inference and about a third of the size of last.pth."""
        path = os.path.join(self.log_dir, name)
        save_atomic({'net': {key: self.model[key].state_dict() for key in self.model}}, path)
        print(f"Saved {path}")

    def out_of_time(self):
        return self.time_limit and time.time() - self.start_time > self.time_limit

    def train_one_epoch(self):
        """Returns False when the run should stop."""
        _ = [self.model[key].train() for key in self.model]
        self.train_dataloader.sampler.set_position(self.epoch, self.batches_done * self.batch_size)
        for batch in self.train_dataloader:
            batch = [b.to(self.device, non_blocking=True) for b in batch]
            loss = self.train_one_step(batch)
            self.ema_loss = (
                self.ema_loss * self.loss_smoothing_rate + loss * (1 - self.loss_smoothing_rate)
                if self.ema_loss is not None else loss
            )
            self.iters += 1
            self.batches_done += 1
            if self.iters % self.log_interval == 0:
                lr = self.optimizer.optimizers['cfm'].param_groups[0]['lr']
                speed = (self.iters - self.first_iter) / (time.time() - self.loop_start)
                print(f"epoch {self.epoch}, step {self.iters}/{self.max_steps}, loss {self.ema_loss:.4f}, "
                      f"lr {lr:.3e}, {speed:.2f} it/s", flush=True)
                self.write_row('train_loss.csv', {'step': self.iters, 'loss_ema': self.ema_loss, 'lr': lr})

            done = self.iters >= self.max_steps
            if self.val_dataloaders and self.val_interval and (done or self.iters % self.val_interval == 0):
                self.validate()
            if self.milestones and self.iters % self.milestones == 0 and not done:
                self.save_weights(f'step_{self.iters:06d}.pth')
            if done or self.iters % self.save_interval == 0 or self.out_of_time():
                self.save_last()
            if done:
                return False
            if self.out_of_time():
                print(f"Time limit reached at step {self.iters}. Run the same command to continue.")
                return False
        self.epoch += 1
        self.batches_done = 0
        return True

    def train(self):
        self.loss_smoothing_rate = 0.99
        # a resumed run gets new noise instead of repeating the noise from step 0
        torch.manual_seed(self.seed + self.iters)
        if self.iters == 0 and self.val_dataloaders and self.val_interval:
            self.validate()
        self.first_iter, self.loop_start = self.iters, time.time()
        while self.iters < self.max_steps and self.epoch < self.n_epochs and self.train_one_epoch():
            pass
        if self.iters >= self.max_steps or self.epoch >= self.n_epochs:
            self.save_weights('ft_model.pth')


def main(args):
    trainer = Trainer(
        config_path=args.config,
        pretrained_ckpt_path=args.pretrained_ckpt,
        data_dir=args.dataset_dir,
        run_name=args.run_name,
        batch_size=args.batch_size,
        steps=args.max_steps,
        max_epochs=args.max_epochs,
        save_interval=args.save_every,
        num_workers=args.num_workers,
        device=args.device,
        filelist=args.filelist,
        val_filelists=args.val_filelists,
        val_interval=args.val_every,
        milestones=args.milestone_every,
        lr=args.lr,
        seed=args.seed,
        log_dir=args.log_dir,
        time_limit_min=args.time_limit_min,
    )
    trainer.train()
    
if __name__ == '__main__':
    if sys.platform == 'win32':
        mp.freeze_support()
        mp.set_start_method('spawn', force=True)

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/presets/config_dit_mel_seed_uvit_xlsr_tiny.yml')
    parser.add_argument('--pretrained-ckpt', type=str, default=None)
    parser.add_argument('--dataset-dir', type=str, default=None,
                        help='Folder of clips; the base folder for relative paths when --filelist is given')
    parser.add_argument('--run-name', type=str, default='my_run')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--max-steps', type=int, default=1000)
    parser.add_argument('--max-epochs', type=int, default=1000)
    parser.add_argument('--save-every', type=int, default=500)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--filelist', type=str, default=None, help='Train on exactly these files, one path per line')
    parser.add_argument('--val-filelists', type=str, nargs='*', default=[], help='Each file is reported as its own column')
    parser.add_argument('--val-every', type=int, default=0, help='Also runs before the first step. 0 = no validation')
    parser.add_argument('--milestone-every', type=int, default=0, help='Keep weights-only checkpoints. 0 = none')
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--seed', type=int, default=1806)
    parser.add_argument('--log-dir', type=str, default=None, help='Overrides log_dir of the config')
    parser.add_argument('--time-limit-min', type=float, default=0, help='Save and stop after this long. 0 = no limit')
    parser.add_argument("--gpu", type=int, help="Which GPU id to use", default=0)
    args = parser.parse_args()
    if not args.dataset_dir and not args.filelist:
        parser.error('give --dataset-dir or --filelist')
    if torch.backends.mps.is_available():
        args.device = "mps"
    else:
        args.device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    main(args)
