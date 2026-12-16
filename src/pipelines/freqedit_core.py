"""Model-independent part of FreqEdit, shared by FreqEditKontext_pipeline.py and FreqEditQwen_pipeline.py.

The two pipelines keep their own denoising loops (transformer calls, latent packing, quality guidance);
everything that decides *what* FreqEdit does at a step lives here:

    FreqEditConfig      all knobs (injection window, wavelet bands, alpha, path compensation, QG window)
    blend_bands()       generalization of utils.correct_with_wavelet_guidance: choose which DWT components
                        are pulled toward the reference velocity
    FreqEditController  per-call state: which steps inject / run QG, the corrected velocity,
                        and the accumulated path compensation
    match_band_energy() tail-step detail-energy matching of the predicted clean latent (study addition,
                        off by default)

With the default config (bands = all detail levels, orient = "all", no alpha cap, window starting at 0,
compensation on) the result is identical to the released FreqEdit code.

DWT naming: a J-level DWT of the velocity gives [LL_J, D_J, ..., D_1]; D_1 is the finest detail level.
Each D_j holds three orientations (LH, HL, HH). The released FreqEdit uses J = 2 and pulls D_1 and D_2,
keeping LL_2 from the model.
"""
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from utils import adaptive_weight, build_image_from_dwt_pyramid, dwt_pyramid

ORIENT_INDEX = {"all": (0, 1, 2), "LHHL": (0, 1), "HH": (2,)}  # pytorch_wavelets order: LH, HL, HH


@dataclass
class FreqEditConfig:
    # high-frequency injection, steps [int(inject_start * N), int(inject_end * N))
    inject_start: float = 0.0
    inject_end: float = 0.3                 # "Inject_time_scale" in the released code
    levels: int = 2                         # J
    wavelet: str = "db4"
    inject_bands: Optional[Tuple[str, ...]] = None   # subset of ("LL", "D1", ..., "DJ"); None = all detail levels
    orient: str = "all"                     # "all" | "HH" | "LHHL": orientations of D_j that are pulled
    use_adaptive_weight: bool = True
    base_alpha: float = 1.6
    gamma: float = 2.0
    alpha_max: Optional[float] = None       # cap on the alpha map (None = no cap, as released)
    # path compensation
    compensation: bool = True
    backward_steps: int = 4
    skip_backward_steps: int = 1            # counted from the start of the injection window
    # quality guidance (Kontext only), steps [int(qg_start * N), int(qg_end * N)), never on an injection step
    qg_start: float = 0.7                   # "QG_time_scale" in the released code
    qg_end: float = 1.0
    qg_lambda: float = 0.0
    # detail-energy matching (study addition, Kontext only; off unless hf_match_start < hf_match_end).
    # On steps [int(hf_match_start * N), int(hf_match_end * N)) the predicted clean latent x0 = z - sigma * v
    # is split by a J-level DWT; each chosen detail band is rescaled so that its energy does not exceed the
    # same band of a reference latent, then v is rebuilt from the rescaled x0. Runs after injection / QG.
    hf_match_start: float = 1.0
    hf_match_end: float = 1.0
    hf_match_bands: Tuple[str, ...] = ("D1", "D2")
    hf_match_ref: str = "xk"                # "xk" = context image of this turn, "x1" = source image X^[1]
    hf_match_mode: str = "global"           # "global" = per channel and orientation, "local" = sliding window
    hf_match_window: int = 8                # window size (in band pixels) for mode "local"
    hf_match_max_gain: float = 1.0          # 1.0 = only attenuate; > 1 also lets a band be amplified
    # diagnostics: per-step band energies of the QG correction and the matching gains (pipe.freqedit_log)
    log_bands: bool = False

    def bands(self):
        if self.inject_bands is None:
            return tuple(f"D{j}" for j in range(1, self.levels + 1))
        bands = tuple(self.inject_bands)
        valid = {"LL"} | {f"D{j}" for j in range(1, self.levels + 1)}
        bad = [b for b in bands if b not in valid]
        if bad:
            raise ValueError(f"inject_bands {bad} not valid for levels={self.levels}; choose from {sorted(valid)}")
        return bands

    def check_hf_match(self):
        valid = {f"D{j}" for j in range(1, self.levels + 1)}
        bad = [b for b in self.hf_match_bands if b not in valid]
        if bad:
            raise ValueError(f"hf_match_bands {bad} not valid for levels={self.levels}; choose from {sorted(valid)}")
        if self.hf_match_ref not in ("xk", "x1"):
            raise ValueError(f"hf_match_ref must be 'xk' or 'x1', got {self.hf_match_ref!r}")
        if self.hf_match_mode not in ("global", "local"):
            raise ValueError(f"hf_match_mode must be 'global' or 'local', got {self.hf_match_mode!r}")

    def to_dict(self):
        d = asdict(self)
        d["inject_bands"] = list(self.bands())
        d["hf_match_bands"] = list(self.hf_match_bands)
        return d


def band_energy(pyramid, levels):
    """Mean squared coefficient of each component of a dwt_pyramid, averaged over batch and channels."""
    out = {"LL": pyramid[0].pow(2).mean().item()}
    for i in range(1, levels + 1):
        out[f"D{levels + 1 - i}"] = pyramid[i].pow(2).mean().item()
    return out


def match_band_energy(v, z, sigma, ref, wavelet="db4", levels=2, bands=("D1", "D2"), mode="global",
                      window=8, max_gain=1.0, eps=1e-8):
    """Rescale detail bands of the predicted clean latent so their energy matches `ref`.

    v, z, ref: unpacked 4D (B, C, H, W) velocity, current latent and reference clean latent.
    Flow matching: z = (1 - sigma) x0 + sigma * noise and v = noise - x0, so x0 = z - sigma * v.
    Gain per band g = sqrt(E_ref / E_x0), clamped to [0, max_gain]; with max_gain = 1 a band is only attenuated.
    Only the change is applied (v - delta / sigma), so a gain of 1 leaves v exactly as it was.
    Returns the new v (same dtype) and {band: mean gain}.
    """
    dtype = v.dtype
    v32, z32, r32 = v.float(), z.float(), ref.float()
    x0 = z32 - sigma * v32
    p = dwt_pyramid(x0, levels, wavelet)
    r = dwt_pyramid(r32, levels, wavelet)
    p_new = [t.clone() for t in p]
    gains = {}
    for b in bands:
        i = levels + 1 - int(b[1:])                     # pyramid index of detail level D_j
        c, cr = p[i], r[i]                              # (B, C, 3, h, w)
        if mode == "global":
            e = c.pow(2).mean(dim=(-2, -1), keepdim=True)
            er = cr.pow(2).mean(dim=(-2, -1), keepdim=True)
        else:
            B, C, O, h, w = c.shape
            pool = lambda t: F.avg_pool2d(t.pow(2).reshape(B, C * O, h, w), window, stride=1, padding=window // 2,
                                          count_include_pad=False)[..., :h, :w].reshape(B, C, O, h, w)
            e, er = pool(c), pool(cr)
        g = (er / (e + eps)).sqrt().clamp(max=max_gain)
        p_new[i] = c * g
        gains[b] = g.mean().item()
    delta = build_image_from_dwt_pyramid(p_new, wavelet) - build_image_from_dwt_pyramid(p, wavelet)
    return (v32 - delta / sigma).to(dtype), gains


def blend_bands(v_pred, v_ref, alpha_map, wavelet="db4", levels=2, bands=None, orient="all"):
    """(1 - alpha) * pred + alpha * ref on the chosen DWT components; the others keep v_pred.

    bands=None and orient="all" reproduce utils.correct_with_wavelet_guidance exactly, including how the
    alpha map is resized (coarsest detail level first, then each finer level from the previous size).
    """
    if bands is None:
        bands = tuple(f"D{j}" for j in range(1, levels + 1))
    keep_or = ORIENT_INDEX[orient]

    dtype = v_pred.dtype
    v_pred = v_pred.to(torch.float32)
    v_ref = v_ref.to(torch.float32)

    pred_pyramid = dwt_pyramid(v_pred, levels, wavelet)
    keep_pyramid = dwt_pyramid(v_ref, levels, wavelet)

    # alpha for each pyramid entry, resized in the same chain as the released code
    alphas = []
    a = alpha_map
    for i in range(1, levels + 1):
        a = F.interpolate(a, size=pred_pyramid[i].shape[-2:], mode="bilinear", align_corners=False)
        alphas.append(a)

    corrected_pyramid = []
    if "LL" in bands:  # LL_J has the size of D_J, so it uses the first alpha of the chain
        corrected_pyramid.append((1 - alphas[0]) * pred_pyramid[0] + alphas[0] * keep_pyramid[0])
    else:
        corrected_pyramid.append(pred_pyramid[0])

    for i in range(1, levels + 1):
        p_pred, p_keep, a = pred_pyramid[i], keep_pyramid[i], alphas[i - 1]
        if f"D{levels + 1 - i}" not in bands:  # pyramid index i is detail level J + 1 - i
            corrected_pyramid.append(p_pred)
            continue
        p_corrected = (1 - a) * p_pred + a * p_keep
        if len(keep_or) < 3:
            drop = [k for k in range(3) if k not in keep_or]
            p_corrected[:, :, drop] = p_pred[:, :, drop]
        corrected_pyramid.append(p_corrected)

    v_corrected = build_image_from_dwt_pyramid(corrected_pyramid, wavelet)
    return v_corrected.to(dtype=dtype)


class FreqEditController:
    """Schedule and state of FreqEdit for one pipeline call."""

    def __init__(self, config: FreqEditConfig, num_inference_steps: int, sigmas, latents):
        self.cfg = config
        self.sigmas = sigmas
        n = num_inference_steps
        self.inject_start = int(config.inject_start * n)
        self.inject_end = int(config.inject_end * n)
        self.qg_start = int(config.qg_start * n)
        self.qg_end = int(config.qg_end * n)
        self.bands = config.bands()
        self.hf_start = int(config.hf_match_start * n)
        self.hf_end = int(config.hf_match_end * n)
        if self.hf_start < self.hf_end:
            config.check_hf_match()
        self.backward_v = torch.zeros_like(latents)
        self.accumulated_cnt = 0
        self.log = {"qg": {}, "hf_match": {}}  # filled only when config.log_bands

    # ---------------------------------------------------------------- schedule
    def inject(self, i):
        return self.inject_start <= i < self.inject_end

    def quality_guidance(self, i):
        # the released code uses `elif`: QG never runs on an injection step
        return self.cfg.qg_lambda > 0 and self.qg_start <= i < self.qg_end and not self.inject(i)

    def hf_match(self, i):
        return self.hf_start <= i < self.hf_end

    # ---------------------------------------------------------------- detail-energy matching
    def match(self, i, v, z, ref):
        """v, z, ref unpacked (B, C, H, W); see match_band_energy."""
        c = self.cfg
        v_new, gains = match_band_energy(v, z, float(self.sigmas[i]), ref, wavelet=c.wavelet, levels=c.levels,
                                         bands=c.hf_match_bands, mode=c.hf_match_mode, window=c.hf_match_window,
                                         max_gain=c.hf_match_max_gain)
        if c.log_bands:
            self.log["hf_match"][i] = gains
        return v_new

    def log_qg(self, i, delta):
        """Band energies of the QG correction (v_q - v), unpacked (B, C, H, W). No-op unless log_bands."""
        if self.cfg.log_bands:
            self.log["qg"][i] = band_energy(dwt_pyramid(delta.float(), self.cfg.levels, self.cfg.wavelet),
                                            self.cfg.levels)

    # ---------------------------------------------------------------- injection
    def reference_velocity(self, i, latents, ref_latents):
        """Velocity that takes the current latents straight to ref_latents at the last sigma."""
        return (ref_latents - latents) / (self.sigmas[-1] - self.sigmas[i])

    def alpha_map(self, v_pred, v_ref):
        if self.cfg.use_adaptive_weight:
            a = adaptive_weight(v_ref, v_pred, self.cfg.base_alpha, gamma=self.cfg.gamma)
        else:
            a = torch.full((v_ref.shape[0], 1, *v_ref.shape[-2:]), self.cfg.base_alpha,
                           device=v_ref.device, dtype=v_ref.dtype)
        if self.cfg.alpha_max is not None:
            a = a.clamp(max=self.cfg.alpha_max)
        return a

    def correct(self, v_pred, v_ref):
        """v_pred, v_ref: unpacked 4D velocities (B, C, H, W)."""
        return blend_bands(v_pred, v_ref, self.alpha_map(v_pred, v_ref), wavelet=self.cfg.wavelet,
                           levels=self.cfg.levels, bands=self.bands, orient=self.cfg.orient)

    # ---------------------------------------------------------------- path compensation
    def accumulate(self, i, noise_pred, corrected_noise_pred):
        if self.cfg.compensation and i - self.inject_start > self.cfg.skip_backward_steps:
            self.backward_v += (self.sigmas[i + 1] - self.sigmas[i]) * (noise_pred - corrected_noise_pred)
            self.accumulated_cnt += 1

    def post_step(self, i, latents):
        """Call right after scheduler.step; adds the accumulated compensation back every backward_steps."""
        if self.accumulated_cnt == self.cfg.backward_steps or i == self.inject_end - 1:
            latents += self.backward_v
            self.accumulated_cnt = 0
            self.backward_v = torch.zeros_like(latents)
        return latents
