"""Hann-windowed, normalized power with axial sectors in image coordinates."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def grid(shape, bands):
    h, w = shape
    u, v = np.meshgrid(np.fft.fftfreq(w), np.fft.fftfreq(h))
    r = np.hypot(u, v)
    theta = np.arctan2(v, u) % np.pi
    band = np.searchsorted(bands, r, side="right") - 1
    sector = (np.floor(theta * (8 / np.pi)).astype(int) % 8)
    window = np.outer(np.hanning(h), np.hanning(w))
    # Parseval normalization for integrated power per window-weighted pixel.
    window /= np.sqrt(window.size * np.sum(window**2))
    return window, r, theta, band, sector


@lru_cache(maxsize=8)
def centered_grid(shape,bands):
    """Same sector centers, radii, Hann normalization and order as sem_agent.Polar."""
    h,w=shape
    y,x=np.fft.fftfreq(h)[:,None],np.fft.fftfreq(w)[None,:]
    r=np.hypot(x,y)
    theta=np.arctan2(y,x)
    band=np.searchsorted(bands,r,side="right")-1
    sector=np.floor(theta*8/np.pi+.5).astype(int)%8
    keep=(r>0)&(band>=0)&(r<bands[-1])
    ids=band[keep]*8+sector[keep]
    win=np.outer(np.hanning(h),np.hanning(w))
    return (keep,ids,win,win.size*np.sum(win**2),np.bincount(ids,minlength=32),
            r[keep],np.cos(2*theta[keep]),np.sin(2*theta[keep]))


def fourier(frame):
    cfg = frame.config
    x = frame.intensity
    if cfg.polar_convention=="centered":
        if cfg.scaling=="fixed" and frame.raw.dtype!=np.uint8:
            raw=frame.raw
            x=((raw//256) if raw.dtype==np.uint16 else np.rint(raw)).astype(np.float64)/255
        keep,ids,win,scale,counts,rad,cos,sin=centered_grid(x.shape,cfg.bands)
        fft=np.fft.fft2(win*(x-x.mean()))
        weights=np.abs(fft[keep])**2/scale
        if cfg.noise_multiplier:
            radius=grid(x.shape,cfg.bands)[1]
            floor=cfg.noise_multiplier*np.median(np.abs(fft[radius>=.5])**2/scale)
            use=weights>max(floor,cfg.epsilon/x.size)
            ids,weights,rad,cos,sin=(t[use] for t in (ids,weights,rad,cos,sin))
            counts=np.bincount(ids,minlength=32)
        if np.ptp(x)==0:
            counts=np.zeros(32,dtype=int)
        return summarize(frame,ids,counts,weights,rad,cos,sin)
    window, radius, theta, band, sector = grid(x.shape, cfg.bands)
    power = np.abs(np.fft.fft2(window * (x - x.mean())))**2
    # High-radius median as a conservative white-noise proxy, fixed before any split.
    tail = power[radius >= 0.5]
    floor = cfg.noise_multiplier * np.median(tail) if tail.size else 0
    keep = (band >= 0) & (band < 4) & (power > max(floor, cfg.epsilon / x.size))
    ids = 8 * band[keep] + sector[keep]
    counts = np.bincount(ids, minlength=32)
    weights = power[keep]
    angles=2*theta[keep]
    return summarize(frame,ids,counts,weights,radius[keep],np.cos(angles),np.sin(angles))


def summarize(frame,ids,counts,weights,rad,cos,sin):
    cfg=frame.config
    frame.frequency_counts = tuple(counts)
    bins = np.bincount(ids, weights=weights, minlength=32).reshape(4, 8)
    radial = bins.sum(axis=1)
    total = radial.sum()
    ok = total > cfg.epsilon
    denom = total if ok else 1.0
    moments = [np.sum(weights * a) / denom for a in (cos,sin)]
    ratio_ok = radial[2] > cfg.epsilon and radial[3] > 0
    return {
        "F01": (radial, radial > 0),
        "F02": (bins.sum(axis=0) / denom, (bins.sum(axis=0) > 0) & ok),
        "F03": (bins.ravel(), counts > 0),
        "F04": ([np.sum(weights * rad) / denom], [ok]),
        "F05": ([radial[3] / radial[2] if ratio_ok else 0], [ratio_ok]),
        "F06": (moments, [ok, ok]),
    }
