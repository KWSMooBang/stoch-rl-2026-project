"""T061: frozen RLinf OpenVLA-OFT RoboTwin SFT (RLinf-OpenVLAOFT-RoboTwin-SFT-<task>) as the base policy of the
RoboTwin residual env (rt_core.py with RT_POLICY=oft).

The model is RLinf's "official" OFT port: Llama-2 7B + DINO-SigLIP, one head-camera image (center-cropped by the env),
a proprio token (qpos, BOUNDS-normalized), and all 25 x 14 action tokens decoded in ONE forward (parallel decoding)
as 256-bin discrete tokens. RLinf evaluates it with do_sample=False (argmax over the bins); RLinf's own RL trains it
with temperature-1.6 token sampling. Here the base is the eval policy: argmax -> no sampling noise, the residual
noise is the only exploration source.

Feature for the residual (FEAT_LAYER = last layer): mean over the 256 head-image patch tokens of the last Llama
layer output (hidden_states[-1], returned by the same forward; the action logits are read from this layer).
Token layout after _build_multimodal_attention: [BOS | 256 image patches | proprio | prompt | 350 action | pad].
Prompt padding is moved to the right by RLinf, so the patch slots are 1..256 for every row.
Same pooling as T058 (pi0.5: last VLM layer, head-camera image tokens).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

from vla_residual import rt_core as R

PYLIB = os.environ.get("RT_OFT_PYLIB", "/workspace/data0/t061/pylib")  # prismatic (openvla-oft RLinf/v0.1, inference-only)
N_PATCH = 256


def center_crop_np(image, crop_scale=0.9, size=224):
    """numpy port of rlinf.envs.utils.center_crop_image (TF: convert_image_dtype -> crop_and_resize bilinear, box =
    centered sqrt(crop_scale) square, output size x size -> clip -> convert_image_dtype(uint8, saturate)), float32
    throughout like the TF CPU kernel. RLinf's version needs tensorflow, which cannot live in this venv (TF 2.15
    needs protobuf < 5, Ray here needs 6). Checked against TF 2.15 by t061_crop_check.py.
    Returns a PIL RGB image (as RLinf's)."""
    from PIL import Image

    img = np.asarray(image)
    assert img.dtype == np.uint8 and img.ndim == 3, (img.dtype, img.shape)
    x = img.astype(np.float32) * np.float32(1.0 / 255.0)
    H, W = x.shape[:2]
    s = np.float32(np.sqrt(np.float32(crop_scale)))
    s = np.clip(s, np.float32(0), np.float32(1))
    off = (np.float32(1) - s) / np.float32(2)
    y1, x1, y2, x2 = off, off, off + s, off + s
    hs = (y2 - y1) * np.float32(H - 1) / np.float32(size - 1)
    ws = (x2 - x1) * np.float32(W - 1) / np.float32(size - 1)
    iy = y1 * np.float32(H - 1) + np.arange(size, dtype=np.float32) * hs
    ix = x1 * np.float32(W - 1) + np.arange(size, dtype=np.float32) * ws
    ty, tx = np.floor(iy).astype(np.int64), np.floor(ix).astype(np.int64)
    by, bx = np.ceil(iy).astype(np.int64), np.ceil(ix).astype(np.int64)
    ly, lx = (iy - ty).astype(np.float32), (ix - tx).astype(np.float32)
    tl, tr = x[ty][:, tx], x[ty][:, bx]
    bl, br = x[by][:, tx], x[by][:, bx]
    lx3 = lx[None, :, None]
    top = tl + (tr - tl) * lx3
    bot = bl + (br - bl) * lx3
    out = top + (bot - top) * ly[:, None, None]
    out = np.clip(out, 0, 1)
    u8 = (out * np.float32(255.5)).astype(np.uint8)
    return Image.fromarray(u8).convert("RGB")


def install_center_crop():
    """Route RoboTwinEnv's center crop (module-level name in robotwin_env) to the numpy port."""
    import rlinf.envs.sim.robotwin.robotwin_env as rte

    rte.center_crop_image = center_crop_np


def oft_cfg(path=None):
    from omegaconf import OmegaConf

    return OmegaConf.create({
        "model_path": path or R.CKPT, "model_type": "openvla_oft", "implement_version": "official",
        "precision": "bf16", "value_type": "action_level", "action_dim": R.ADIM, "num_action_chunks": R.H,
        "use_proprio": True, "proprio_dim": R.ADIM, "use_film": False, "unnorm_key": f"{R.TASK}_1k",
        "center_crop": True, "max_prompt_length": 512, "vocab_size": 32000, "hidden_size": 4096,
        "add_value_head": False, "image_size": [224, 224], "is_lora": False, "num_images_in_input": 1,
        "attn_implementation": "flash_attention_2", "low_cpu_mem_usage": True, "trust_remote_code": True,
    })


class FrozenOFT:
    """act(obs, noise) -> (actions [B, 25, 14] f32 absolute joint targets, raw feature [B, 4096]). `noise` is ignored
    (argmax decoding); kept for the rt_core interface."""

    def __init__(self, device="cuda", do_sample=False, temperature=1.0):
        if PYLIB not in sys.path:
            sys.path.insert(0, PYLIB)
        os.environ.setdefault("ROBOT_PLATFORM", "ALOHA")
        from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK

        assert (NUM_ACTIONS_CHUNK, ACTION_DIM) == (R.H, R.ADIM), (
            f"prismatic constants {NUM_ACTIONS_CHUNK}x{ACTION_DIM}, expected {R.H}x{R.ADIM} (ROBOT_PLATFORM=ALOHA)")
        from rlinf.models.embodiment.openvla_oft import get_model

        m = get_model(oft_cfg(), torch.bfloat16).to(device)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self.m = m
        self.device = next(m.parameters()).device
        self.noise_shape = (R.H, R.ADIM)
        self.do_sample, self.temperature = do_sample, temperature
        self._h = None
        orig = m._discrete_prediction

        def dp(*a, **k):
            out = orig(*a, **k)
            self._h = out[3]  # last_hidden_states (B, seq, 4096)
            return out

        m._discrete_prediction = dp
        # OpenVLA-OFT was trained (and RLinf's openvla-oft install runs it) with moojink/transformers-openvla-oft
        # 4.40.1, whose Llama SDPA attention is bidirectional: every query attends to all non-pad keys. Stock
        # transformers 4.57 (this venv, needed by the rest of RLinf) would apply a causal mask. Pass the fork's mask
        # explicitly as a 4-D bool mask (4.57 uses a 4-D mask as is). Fork SDPA path: mask = last row of its causal+pad
        # mask copied to every query = all non-pad keys (RLinf pads on the right), is_causal=False -> same mask.
        self.bidir = os.environ.get("RT_OFT_BIDIR", "1") == "1"
        attn_impl = getattr(m.language_model.config, "_attn_implementation", None)
        self.attn_impl = attn_impl
        if self.bidir:
            assert attn_impl == "sdpa", f"bidirectional 4-D mask needs sdpa attention, model uses {attn_impl}"
        lm_fwd = m.language_model.forward

        def lm_forward(*a, attention_mask=None, **k):
            if self.bidir and attention_mask is not None and attention_mask.dim() == 2:
                am = attention_mask.bool()
                attention_mask = am[:, None, None, :].expand(am.shape[0], 1, am.shape[1], am.shape[1])
            # memory: RLinf asks for all 33 hidden states but reads only hidden_states[-1] (= the post-norm last
            # layer output); return just that one (saves ~1.2 GB at batch 4, the 24 GB GPU holds a 15 GB model)
            if k.get("output_hidden_states", False):
                k["output_hidden_states"] = False
                cap = {}
                hk = m.language_model.model.norm.register_forward_hook(lambda mod, i, o: cap.__setitem__("h", o))
                try:
                    out = lm_fwd(*a, attention_mask=attention_mask, **k)
                finally:
                    hk.remove()
                out.hidden_states = (cap["h"],)
                return out
            return lm_fwd(*a, attention_mask=attention_mask, **k)

        m.language_model.forward = lm_forward
        self.f_mean = self.f_std = None
        if R.FEAT_STATS.exists():
            st = np.load(R.FEAT_STATS)
            self.f_mean = torch.as_tensor(st["mean"], device=self.device)
            self.f_std = torch.as_tensor(st["std"], device=self.device)

    def noise(self, n, gen):
        return torch.zeros(n, *self.noise_shape)

    @torch.no_grad()
    def act(self, obs, noise=None, gen=None):
        B = obs["states"].shape[0]
        mb = int(os.environ.get("RC_POLICY_MB", "4"))
        acts, feats = [], []
        for s in range(0, B, mb):
            sl = slice(s, min(B, s + mb))
            sub = {"main_images": obs["main_images"][sl], "states": obs["states"][sl],
                   "task_descriptions": obs["task_descriptions"][sl]}
            if gen is not None:  # sampled mode (determinism check only): torch.multinomial uses the global CUDA RNG
                torch.cuda.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=gen)))
            a, _ = self.m.predict_action_batch(env_obs=sub, calulate_logprobs=False, calulate_values=False,
                                               do_sample=self.do_sample, temperature=self.temperature, top_k=-1)
            acts.append(torch.as_tensor(np.asarray(a), dtype=torch.float32))
            feats.append(self._h[:, 1:1 + N_PATCH].float().mean(1))
            self._h = None
        f = torch.cat(feats, 0)
        if os.environ.get("RT_EMPTY_CACHE", "1") == "1":
            torch.cuda.empty_cache()
        return torch.cat(acts, 0), f

    def standardize(self, f):
        if self.f_mean is None:
            return torch.zeros_like(f)
        return ((f - self.f_mean) / self.f_std).clamp(-5, 5)
