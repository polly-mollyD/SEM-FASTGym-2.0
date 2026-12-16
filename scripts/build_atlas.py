"""Make a local explorer of all training maps, plus two static scientific figures."""
import argparse
from base64 import b64encode
import csv
import json
import os
from pathlib import Path
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
import numpy as np

from sem_research.feature_research.artifacts import checksum, output_dir, write_json
from sem_research.feature_research.database import open_bank, read_json, volume
from sem_research.feature_research.sensitivity import AXES, plane

INK = "#14334A"
GRAY = "#425F73"
TEAL = "#006D69"
SEQ = ["#122f53","#196a88","#20a49d","#a5db99","#ffdf78"]
DIV = ["#214677","#428bb4","#f1f3eb","#db8a53","#a13333"]


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def example(cubes, names, vid, dest):
    fig = plt.figure(figsize=(13, 5.85), facecolor="white")
    fig.text(.028,.924, "Sharpness and directional response", weight="bold", color=INK, fontsize=21)
    fig.text(.029,.863, f"{vid}    /    Real SEM frames    /    Coordinates in lattice steps    /    "
             "The outlined cell marks the expert setting", color=GRAY, fontsize=11)
    for i, (name, title, ab, color) in enumerate([
            ("steer_lmin_s2","Sharpness  ·  U01","ZX",SEQ),
            ("qx","Horizontal contrast  ·  Qx","ZX",DIV),
            ("qy","Diagonal contrast  ·  Qy","ZY",DIV)]):
        a,b = ab
        left = .055 + .327*i
        ax = fig.add_axes([left,.207,.26,.578])
        values = plane(cubes[..., names.index(name)],a,b)
        h = len(values)//2
        cmap = LinearSegmentedColormap.from_list(name, color)
        if i:
            limit = np.nanmax(np.abs(cubes[..., [names.index("qx"), names.index("qy")]]))
            norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
        else:
            norm = Normalize(np.nanmin(values), np.nanmax(values))
        im = ax.imshow(values,cmap=cmap,norm=norm,interpolation="nearest")
        ax.set_title(title, fontsize=12, color=INK, loc="left", weight="bold", pad=10)
        ax.set_xticks(range(len(values)),range(-h,h+1))
        ax.set_yticks(range(len(values)),range(h,-h-1,-1))
        ax.set_xlabel(a, color=INK, weight="bold",labelpad=1)
        ax.set_ylabel(b, color=INK, weight="bold",rotation=0,labelpad=9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=GRAY, labelsize=10)
        for y,x in np.ndindex(values.shape):
            v=values[y,x]
            r,g,b,_ = cmap(norm(v))
            fg = INK if .299*r+.587*g+.114*b>.63 else "white"
            label = f"{v:.1f}" if not i else f"{v:.2f}".replace("-0.00","0.00")
            ax.text(x,y,label,ha="center",va="center",fontsize=8.2,color=fg)
        for width,edge in [(3.5,"white"),(1.7,INK)]:
            ax.add_patch(plt.Rectangle((h-.49,h-.49),.98,.98,fill=False,lw=width,ec=edge))
        bar = fig.colorbar(im,cax=fig.add_axes([left,.11,.26,.018]),orientation="horizontal")
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0,labelsize=9,colors=GRAY)
    fig.text(.029,.021,"Zhang et al.  ·  SEM-FASTGym v1.0  ·  DOI 10.5281/zenodo.25042491  ·  CC BY 4.0"
             "        |        Third coordinate fixed at zero. Values shown are rounded.",fontsize=9,color=GRAY)
    fig.savefig(dest/"example.png",dpi=145)
    plt.close(fig)


def matrix(summary, dest, n_vol):
    fig = plt.figure(figsize=(14, 14),facecolor="white")
    fig.text(.03,.957,"How features vary across the lattice",weight="bold",color=INK,fontsize=23)
    fig.text(.03,.923,f"Median share of within-volume variance (%)    /    {n_vol} training volumes    /    "
             "Single-axis effects and pairwise interactions",color=GRAY,fontsize=12)
    cmap=LinearSegmentedColormap.from_list("blue",["#f2f6f7","#97d4c7","#269897","#135584","#142F55"])
    keys = [a+"_main_pct" for a in AXES] + ["ZX_pct","ZY_pct","XY_pct"]
    width = (len(summary)+1)//2
    for side in range(2):
        subset = summary[side*width:(side+1)*width]
        a = np.array([[float(r[k]) if r[k] else np.nan for k in keys] for r in subset])
        ax=fig.add_axes([.19+side*.49,.111,.285,.765])
        ax.imshow(a, cmap=cmap, vmin=0,vmax=75, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(6),["Z","X","Y","Z×X","Z×Y","X×Y"],weight="bold")
        ax.set_yticks(range(len(subset)),[r['group']+"   "+r['feature'] for r in subset])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelsize=10, colors=INK,pad=6)
        ax.spines[:].set_visible(False)
        ax.axvline(2.5,lw=3,color="white")
        for y,x in np.ndindex(a.shape):
            v=a[y,x]
            ax.text(x,y,f"{v:.1f}" if np.isfinite(v) else "–",ha="center",va="center",
                    color="white" if v>34 else INK,fontsize=10)
        for j in range(1,len(subset)):
            if subset[j]["group"]!=subset[j-1]["group"]:
                ax.axhline(j-.5,lw=2,color="white")
    fig.text(.03,.067,"Darker cells indicate more variation linked to an axis or pair. "
             "A strong effect can still be symmetric around zero.",color=INK,fontsize=11)
    fig.text(.03,.042,"Medians use equal volume weights. Higher-order variation is omitted. "
             "These shares do not measure prediction accuracy.",color=GRAY,fontsize=10)
    fig.text(.03,.019,"Zhang et al.  ·  SEM-FASTGym v1.0  ·  DOI 10.5281/zenodo.25042491  ·  CC BY 4.0",
             color=GRAY,fontsize=9)
    fig.savefig(dest/"sensitivity.png",dpi=150)
    plt.close(fig)


def build(args):
    report = read_json(args.run / "run.json")
    split = read_json(args.run / "split.json")
    header, complete, ext = open_bank(args.bank, args.data)
    if (report["train"] != split["train"] or set(split["val"]) & set(split["train"])
            or checksum(args.run / "split.json") != report["split_sha256"]
            or checksum(args.bank / "complete.json") != report["inputs_sha256"]):
        raise ValueError("Incompatible analysis or split")
    for filename,digest in report["checksums"].items():
        if checksum(args.run / filename) != digest:
            raise ValueError(f"{filename} changed")
    summary = read_rows(args.run / "sensitivity_details.csv")
    if [r["feature"] for r in summary] != list(ext.feature_names()):
        raise ValueError("Unexpected feature ordering")
    dest = output_dir(args.output, "atlas")
    try:
        base=quote(Path(os.path.relpath(args.data, dest)).as_posix(),safe="/.")
    except ValueError:
        base=args.data.resolve().as_uri()
    content=dict(volumes={},metadata=summary,base=base,seq=SEQ,div=DIV,
                 features=json.loads(ext.schema.serialize())["scalars"],fold=split["fold"])
    for vid in split["train"]:
        values,valid,_,labels,_ = volume(args.bank,args.data,vid,header,complete)
        size=int(header["volumes"][vid]["grid_size"])
        cube = np.where(valid,values,np.nan).astype("<f4")
        # A separate contiguous block per volume keeps selection inexpensive.
        content["volumes"][vid] = dict(info=header["volumes"][vid],
            images=[r["filename"] for r in labels], raw=b64encode(cube.tobytes()).decode("ascii"))
        if vid==split["train"][0]:
            example(cube.reshape(size,size,size,-1),ext.feature_names(),vid,dest)
    matrix(summary,dest,len(split["train"]))
    template=Path(__file__).with_name("atlas.html")
    text=template.read_text(encoding="utf-8")
    payload=json.dumps(content,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    (dest/"index.html").write_text(text.replace("__PAYLOAD__",payload),encoding="utf-8")
    write_json(dest/"run.json",dict(id=dest.name,bank=args.bank.name,analysis=args.run.name,
               n_maps=report["plane_count"],template_sha256=checksum(template),
               script_sha256=checksum(__file__),generated={p.name:checksum(p) for p in dest.iterdir()}))
    print(dest)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--bank",type=Path,required=True)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--output",type=Path,default=Path("outputs"))
    build(cli.parse_args())
