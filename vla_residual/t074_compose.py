"""T074: side-by-side presentation video from two rendered episodes (CPU only, no simulator).

Input: two frame directories written by t074_render_rt.py / t074_render_ms.py, each with meta_render1.json and
<cam>/%05d.jpg. The left panel is the frozen base, the right panel the residual policy.
Layout (W = 2 x panel width): top banner with the two labels, the panels, and a bottom strip per panel with the
decision (chunk) progress: one segment per decision, the current one filled, a tick + short "chunk k" flash at each
decision start. Panel border turns green while the task's success check is true at that frame (success_now).
--pip_cam <cam>: that camera (e.g. the policy's head camera) is pasted as a small inset (bottom-left, --pip_w px).
End: last frames held for --hold s with a large "Success" / "Fail" badge (= success_once, the evaluation metric).
The shorter episode is padded with its last frame so both sides have the same length.
Outputs: <out>.mp4 (H.264, yuv420p, 30 fps), <out>.gif (width <= 960, <= 5 MB), <out>_thumb_{base,residual}.png
(representative frame per side, without overlays) and <out>_thumb_pair.png (labeled pair).
usage: python vla_residual/t074_compose.py --base <dir> --res <dir> --cam head --out /outputs/StochRL/t074/rt_seed<s>_side_by_side
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FFMPEG = "/usr/bin/ffmpeg"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
GREEN, RED, GREY, WHITE, DARK = (46, 170, 80), (215, 55, 55), (150, 150, 150), (255, 255, 255), (22, 24, 28)
ACCENT = (240, 180, 40)


def font(sz, bold=True):
    return ImageFont.truetype(FONT_B if bold else FONT_R, sz)


def load(d, cam):
    d = Path(d)
    m = json.loads((d / "meta_render1.json").read_text())
    files = sorted((d / cam).glob("*.jpg"))
    assert len(files) == m["n_frames"], (d, len(files), m["n_frames"])
    return m, files


def resample(n_src, src_dt, speed, fps):
    """indices into the source frame list for output frames at `fps` with playback `speed` x real time."""
    T = n_src * src_dt
    n_out = max(1, int(round(T / speed * fps)))
    t = np.arange(n_out) * speed / fps
    return np.minimum((t / src_dt).round().astype(int), n_src - 1)


def badge(draw, cx, cy, text, color, sz):
    f = font(sz)
    w, h = draw.textbbox((0, 0), text, font=f)[2:]
    pad = sz // 3
    draw.rounded_rectangle([cx - w / 2 - pad, cy - h / 2 - pad, cx + w / 2 + pad, cy + h / 2 + pad * 1.4],
                           radius=pad, fill=color)
    draw.text((cx - w / 2, cy - h / 2), text, font=f, fill=WHITE)


def compose(a):
    mb, fb = load(a.base, a.cam)
    mr, fr = load(a.res, a.cam)
    pb = load(a.base, a.pip_cam)[1] if a.pip_cam else None
    pr = load(a.res, a.pip_cam)[1] if a.pip_cam else None
    assert mb["seed"] == mr["seed"], (mb["seed"], mr["seed"])
    src_dt = float(mb["timestep"]) * int(mb["every"]) if a.src_dt is None else a.src_dt
    n = max(len(fb), len(fr))
    T = n * src_dt
    speed = a.speed if a.speed else max(1.0, round(T / a.target_s * 2) / 2)
    idx = resample(n, src_dt, speed, a.fps)
    w0, h0 = Image.open(fb[0]).size
    pw, ph = (a.panel_w, int(round(a.panel_w * h0 / w0))) if a.panel_w else (w0, h0)
    top, bot, gap, brd = 64, 46, 12, 5
    W, H = 2 * pw + 3 * gap, top + ph + bot + gap
    W += W % 2; H += H % 2
    n_dec = len(mb["dec_start_frame"])
    sides = [dict(m=mb, f=fb, p=pb, label=a.label_base, ok=bool(mb["success_once"])),
             dict(m=mr, f=fr, p=pr, label=a.label_res, ok=bool(mr["success_once"]))]
    flash = int(round(a.flash_s * a.fps))
    tmp = Path(tempfile.mkdtemp(prefix="t074c_", dir=a.tmp))
    cache = {}

    def frame(side, k, final=False):
        m, files = side["m"], side["f"]
        j = min(k, len(files) - 1)
        if (id(side), j) not in cache:
            cache.clear() if len(cache) > 64 else None
            im0 = Image.open(files[j]).convert("RGB").resize((pw, ph), Image.LANCZOS)
            if side["p"] is not None:
                pim = Image.open(side["p"][j]).convert("RGB")
                qw = a.pip_w
                qh = int(round(qw * pim.size[1] / pim.size[0]))
                pim = pim.resize((qw, qh), Image.LANCZOS)
                x, y = 10, ph - qh - 10
                ImageDraw.Draw(im0).rectangle([x - 2, y - 2, x + qw + 1, y + qh + 1], fill=WHITE)
                im0.paste(pim, (x, y))
                dd = ImageDraw.Draw(im0)
                fl = font(14)
                dd.rectangle([x, y, x + dd.textbbox((0, 0), a.pip_label, font=fl)[2] + 10, y + 20], fill=(0, 0, 0))
                dd.text((x + 5, y + 2), a.pip_label, font=fl, fill=WHITE)
            cache[(id(side), j)] = im0
        im = cache[(id(side), j)].copy()
        succ_now = bool(m["succ_now"][j]) if m["succ_now"] else False
        d = ImageDraw.Draw(im)
        ds = m["dec_start_frame"]
        dec = int(np.searchsorted(ds, j, side="right")) - 1
        dec = max(0, min(dec, n_dec - 1))
        txt = f"chunk {dec + 1}/{n_dec}"
        f = font(20)
        tw = d.textbbox((0, 0), txt, font=f)[2]
        d.rounded_rectangle([pw - tw - 22, 8, pw - 8, 40], radius=8, fill=(0, 0, 0))
        d.text((pw - tw - 15, 11), txt, font=f, fill=WHITE)
        return im, succ_now, dec

    out_frames = []
    hold = int(round(a.hold * a.fps))
    for oi in list(range(len(idx))) + [None] * hold:
        final = oi is None
        k = idx[-1] if final else idx[oi]
        canvas = Image.new("RGB", (W, H), DARK)
        cd = ImageDraw.Draw(canvas)
        for s, side in enumerate(sides):
            x0 = gap + s * (pw + gap)
            im, succ_now, dec = frame(side, k)
            j = min(k, len(side["f"]) - 1)
            ended = k >= len(side["f"]) - 1
            col = GREEN if succ_now else (70, 74, 80)
            cd.rectangle([x0 - brd, top - brd, x0 + pw + brd - 1, top + ph + brd - 1], fill=col)
            canvas.paste(im, (x0, top))
            f = font(26)
            tw = cd.textbbox((0, 0), side["label"], font=f)[2]
            cd.text((x0 + (pw - tw) / 2, 16), side["label"], font=f,
                    fill=WHITE if s == 0 else ACCENT)
            # decision progress strip
            ds = side["m"]["dec_start_frame"]
            nf = len(side["f"])
            y = top + ph + 14
            bx0, bx1 = x0, x0 + pw
            cd.rectangle([bx0, y, bx1, y + 10], fill=(60, 63, 68))
            cd.rectangle([bx0, y, bx0 + (bx1 - bx0) * min(1.0, j / max(1, nf - 1)), y + 10], fill=GREY)
            for q, st in enumerate(ds):
                xx = bx0 + (bx1 - bx0) * st / max(1, nf - 1)
                cd.rectangle([xx - 1, y - 4, xx + 2, y + 14], fill=ACCENT)
            # flash at a decision start
            if not final and any(0 <= oi - int(np.searchsorted(idx, st)) < flash for st in ds[1:]):
                f2 = font(18)
                cd.rounded_rectangle([x0 + 8, top + 8, x0 + 190, top + 40], radius=8, fill=ACCENT)
                cd.text((x0 + 16, top + 12), f"new chunk {dec + 1}", font=f2, fill=DARK)
            fs = font(15, bold=False)
            cd.text((bx0, y + 15), f"t = {j * src_dt:4.1f} s", font=fs, fill=GREY)
            if final or ended and a.badge_on_end:
                badge(cd, x0 + pw * a.badge_x, top + ph * a.badge_y, "Success" if side["ok"] else "Fail",
                      GREEN if side["ok"] else RED, 54)
        if speed != 1:
            fs = font(15, bold=False)
            cd.text((W - 120, H - 24), f"{speed:g}x speed", font=fs, fill=GREY)
        p = tmp / f"{len(out_frames):05d}.png"
        canvas.save(p)
        out_frames.append(p)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mp4 = out.with_suffix(".mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(tmp / "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow",
                    "-movflags", "+faststart", "-r", str(a.fps), str(mp4)], check=True)
    gif = out.with_suffix(".gif")
    for gw, gfps, colors in ((960, 15, 128), (960, 12, 96), (800, 12, 96), (720, 10, 64), (640, 10, 64)):
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                        f"fps={gfps},scale={gw}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors={colors}"
                        f":stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                        str(gif)], check=True)
        if gif.stat().st_size <= 5_000_000:
            break
    # thumbnails: representative frame = residual's first success-now frame (else 70 % of the episode), both sides
    sn = mr["succ_now"]
    jr = next((i for i, x in enumerate(sn) if x), int(0.7 * len(fr)))
    jr = min(len(fr) - 1, jr + int(round(0.5 / src_dt)))
    jb = min(jr, len(fb) - 1)
    tb, trs = Image.open(fb[jb]).convert("RGB"), Image.open(fr[jr]).convert("RGB")
    tb.save(str(out) + "_thumb_base.png")
    trs.save(str(out) + "_thumb_residual.png")
    pair = Image.new("RGB", (2 * w0 + 3 * gap, h0 + top + gap), DARK)
    pd = ImageDraw.Draw(pair)
    for s, (im, side) in enumerate(((tb, sides[0]), (trs, sides[1]))):
        x0 = gap + s * (w0 + gap)
        pair.paste(im, (x0, top))
        f = font(26)
        lab = f"{side['label']} - {'Success' if side['ok'] else 'Fail'}"
        tw = pd.textbbox((0, 0), lab, font=f)[2]
        pd.text((x0 + (w0 - tw) / 2, 16), lab, font=f, fill=GREEN if side["ok"] else RED)
    pair.save(str(out) + "_thumb_pair.png")
    for p in out_frames:
        p.unlink()
    tmp.rmdir()
    info = dict(seed=mb["seed"], cam=a.cam, pip_cam=a.pip_cam, speed=speed, fps=a.fps, n_out=len(out_frames),
                duration_s=round(len(out_frames) / a.fps, 2), sim_s_base=round(len(fb) * src_dt, 2),
                sim_s_res=round(len(fr) * src_dt, 2), base_success=sides[0]["ok"], res_success=sides[1]["ok"],
                mp4=str(mp4), mp4_mb=round(mp4.stat().st_size / 2 ** 20, 2), gif=str(gif),
                gif_mb=round(gif.stat().st_size / 2 ** 20, 2), thumb_frames=dict(base=jb, residual=jr))
    Path(str(out) + "_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--cam", default="head")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--speed", type=float, default=0, help="playback speed x real time (0 = auto, <= target_s)")
    ap.add_argument("--target_s", type=float, default=18)
    ap.add_argument("--src_dt", type=float, default=None, help="sim seconds between source frames (default meta)")
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--panel_w", type=int, default=0)
    ap.add_argument("--pip_cam", default="")
    ap.add_argument("--pip_w", type=int, default=208)
    ap.add_argument("--pip_label", default="robot head camera (policy input)")
    ap.add_argument("--badge_y", type=float, default=0.5, help="badge centre, fraction of the panel height")
    ap.add_argument("--badge_x", type=float, default=0.5, help="badge centre, fraction of the panel width")
    ap.add_argument("--flash_s", type=float, default=0.5, help="duration of the \"new chunk\" flash")
    ap.add_argument("--badge_on_end", type=int, default=0)
    ap.add_argument("--label_base", default="Frozen VLA (base)")
    ap.add_argument("--label_res", default="VLA + residual (GRPO)")
    ap.add_argument("--tmp", default="/workspace/data0/t074")
    compose(ap.parse_args())


if __name__ == "__main__":
    main()
