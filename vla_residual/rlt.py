"""T042: RL token (RLT) on top of the frozen pi0.5 prefix -> z_rl (2048) as the residual's VLA feature.

RLinf b665e18 RLTTokenTransformer (encoder + autoregressive decoder) with the RLinf ManiSkill stage-1 example values:
input/embed 2048, 2 layers, 8 heads, mlp_ratio 4, rlt_image_only=False (whole prefix = 3 image slots + prompt),
rlt_use_mask=True. prefix_seq_len = 968 = our pi0.5 prefix length (3 x 256 image tokens + 200 prompt tokens).
pi0.5 stays frozen (no vla_loss); only the RLT module is trained (vla_residual/rlt_stage1.py).

The prefix comes from pi0.5's own `build_prefix_cache` output inside the forward that produces the base chunk
(captured in core.VLABase), so z_rl costs no extra VLA forward. The SAME `encode()` is used offline (stage 1,
probes, z stats) and inside the env, so env z_rl == offline z_rl up to the prefix itself.

Masked prefix positions: z_rl is invariant to their values (key-padding mask in both encoder layers; only the
appended RL token is read out), and the decoder zero-fills masked teacher inputs and masks the loss. The stage-1
cache therefore stores only valid tokens and re-pads with zeros (`pad_prefix`), which is exactly equivalent.
"""
from __future__ import annotations

import torch

PREFIX_LEN = 968
RLT_KW = dict(input_dim=2048, embed_dim=2048, prefix_seq_len=PREFIX_LEN, num_layers=2, num_heads=8, mlp_ratio=4.0,
              dropout_rate=0.0)
ZCLIP = 5.0


def build_rlt():
    from rlinf.models.embodiment.modules.rlt_token_transformer import RLTTokenTransformer

    return RLTTokenTransformer(**RLT_KW)


def build_encoder():
    from rlinf.models.embodiment.modules.rlt_token_transformer import RLTTokenEncoder

    return RLTTokenEncoder(**RLT_KW)


# ---------------------------------------------------------------- compact (exactly equivalent) forward
# Only ~263 of the 968 prefix positions are valid (image slot 0 + prompt tokens). RLinf's modules use absolute
# positional encodings added to the inputs, a key-padding mask, and (decoder) a causal mask, so dropping positions
# that can never act as keys gives the same outputs:
#   encoder: keep valid positions (+ their original pos enc) and the RL token -> identical z_rl.
#   decoder: keep p=0 (RL token), valid p, and p with valid p-1 (their input is a valid teacher token) -> identical
#            outputs at every valid position -> identical masked MSE.
# test_compact() checks this against the RLinf full-length forward (logged by rlt_stage1).
def _gather_idx(keep):
    """keep [B,S] bool -> idx [B,L] (positions, ascending, padded with 0), valid [B,L] bool."""
    n = keep.sum(1)
    L = int(n.max())
    order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)[:, :L]
    valid = torch.arange(L, device=keep.device)[None] < n[:, None]
    return torch.where(valid, order, torch.zeros_like(order)), valid


def _layers(layers, x, key_valid, attn_mask=None):
    for layer in layers:
        x = layer(x, mask=key_valid, attn_mask=attn_mask)
    return x


def encoder_compact(enc, x, mask):
    """== RLTTokenEncoder.forward(x, mask) (rlt_use_mask=True). x [B,968,D], mask [B,968] bool -> [B,1,D]."""
    idx, valid = _gather_idx(mask)
    B = x.shape[0]
    xe = enc.input_proj(torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[-1])))
    xe = xe + enc.prefix_pos_enc[idx].to(dtype=xe.dtype)
    rl = (enc.rl_token_embed.to(xe.dtype) + enc.rl_token_pos_enc.to(xe.dtype))[None].expand(B, -1, -1)
    h = torch.cat([xe, rl], 1)
    kv = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool, device=x.device)], 1)
    return _layers(enc.layers, h, kv)[:, -1:]


def decoder_loss_compact(dec, rl_tokens, x, mask):
    """== RLTTokenTransformer.loss's MSE given rl_tokens [B,1,D], target x [B,968,D], mask [B,968] bool."""
    B, S, D = x.shape
    prev = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=x.device), mask[:, :-1]], 1)  # input p valid
    keep = mask | prev
    idx, valid = _gather_idx(keep)
    tgt = x.detach().to(rl_tokens.dtype)
    shifted = torch.cat([torch.zeros_like(tgt[:, :1]), tgt[:, :-1]], 1)  # input at p = target p-1
    shifted = shifted.masked_fill(~prev[..., None], 0)
    inp = torch.gather(shifted, 1, idx[..., None].expand(-1, -1, D))
    inp = dec.teacher_input_proj(inp)
    is0 = (idx == 0) & valid
    inp = torch.where(is0[..., None], rl_tokens.expand(-1, inp.shape[1], -1).to(inp.dtype), inp)
    inp = inp + dec.decoder_pos_enc[idx].to(inp.dtype)
    kvalid = torch.gather(prev, 1, idx) & valid
    L = idx.shape[1]
    causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), diagonal=1)
    out = dec.output_proj(_layers(dec.layers, inp, kvalid, attn_mask=causal)).float()
    tmask = (torch.gather(mask, 1, idx) & valid).float()[..., None]
    tg = torch.gather(x.float(), 1, idx[..., None].expand(-1, -1, D))
    se = ((out - tg) ** 2 * tmask).sum()
    return se / torch.clamp(mask.float().sum() * D, min=1.0)


def rlt_loss_compact(model, x, mask):
    z = encoder_compact(model.encoder, x, mask)
    return decoder_loss_compact(model.decoder, z, x, mask), z


@torch.no_grad()
def encode(enc, prefix_out, prefix_mask):
    """enc: RLTTokenEncoder (fp32 params). prefix_out [B,968,2048], prefix_mask [B,968] bool -> z_rl [B,2048] fp32.
    bf16 autocast matmuls (same setting as stage-1 training). Used offline and inside the env."""
    dev = next(enc.parameters()).device
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = encoder_compact(enc, prefix_out.to(dev), prefix_mask.to(dev).bool())
    return z.reshape(z.shape[0], -1).float()


@torch.no_grad()
def test_compact(model, x, mask):
    """Compact vs RLinf full-length forward, fp32 (no autocast) and bf16 autocast."""
    out = {}
    for name, ac in (("fp32", False), ("bf16", True)):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
            lf, info = model(x, mask)
            zf = info["z_rl"].float()
            lc, zc = rlt_loss_compact(model, x, mask)
            zc = zc.reshape(zc.shape[0], -1).float()
        out[name] = dict(loss_full=float(lf), loss_compact=float(lc), loss_rel_diff=abs(float(lf - lc)) / float(lf),
                         z_max_abs_diff=float((zf - zc).abs().max()), z_abs_mean=float(zf.abs().mean()),
                         z_rel_diff=float((zf - zc).norm() / zf.norm()))
    return out


def pad_prefix(tokens_list, masks, device, dtype=torch.bfloat16):
    """tokens_list: list of [n_valid_i, 2048] (valid prefix tokens in order); masks [B,968] bool -> [B,968,2048]."""
    B = len(tokens_list)
    x = torch.zeros(B, PREFIX_LEN, RLT_KW["input_dim"], device=device, dtype=dtype)
    m = masks.to(device)
    for i, t in enumerate(tokens_list):
        x[i, m[i]] = t.to(device=device, dtype=dtype)
    return x, m


def load_encoder(path, device):
    """Load the encoder half of a stage-1 checkpoint + train z statistics."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    enc = build_encoder()
    sd = {k[len("encoder."):]: v for k, v in ck["rlt"].items() if k.startswith("encoder.")}
    enc.load_state_dict(sd)
    enc = enc.to(device).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    st = ck.get("z_stats")
    assert st is not None, f"{path}: no z_stats (run rlt_stage1.py --phase stats)"
    mean = torch.as_tensor(st["mean"], device=device).float()
    std = torch.as_tensor(st["std"], device=device).float()
    return enc, mean, std


def standardize(z, mean, std):
    return ((z - mean) / std).clamp(-ZCLIP, ZCLIP)
