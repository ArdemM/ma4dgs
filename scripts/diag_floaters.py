"""Floater-Diagnose für Modelle des eigenen Trainers (4DAnyone-Szenen mit masks/).

Floater heißt hier: Deckung, die nicht zur Person gehört. Bezug ist der Visual Hull des
Frames aus allen Masken, bewusst großzügig gerechnet (Masken um --hull-dilate Pixel erweitert,
bis zu --hull-tolerance Kameras dürfen widersprechen). Was außerhalb dieses Hulls liegt, gehört
sicher nicht zur Person. Floater innerhalb des Hulls erfassen die Hull-Maße nicht, sie sind also
eine untere Schranke. Dafür gibt es zusätzlich die Tiefenstreuung (Schleier vor der Oberfläche).

Pro Lauf und Frame:
  3D    Gaußsche zum Zeitpunkt t: Abstand des Mittelpunkts vom Hull in cm, Anteil der effektiven
        Opazität σ·σ(t) je Abstandsklasse und Kennwerte je Klasse (Dauer, |v|, |t − μₜ|,
        |t − μₜ|/s, Grund-Opazität, σ(t), größte Achse), gewichtet mit der effektiven Opazität.
  Bild  Renderings aus allen Kameras und aus Zwischenansichten (Azimut mittig zwischen den
        Kameras eines Rings, Höhe mittig zwischen zwei Ringen), jeweils:
        - vis_*: Anteil der sichtbaren (komponierten, also mit Verdeckung) Deckung, der von
          Gaußschen der jeweiligen Abstandsklasse stammt,
        - out_hull: Anteil der Deckung außerhalb der projizierten Hull-Silhouette (um --margin
          Pixel erweitert), bei den echten Kameras zusätzlich out_mask (außerhalb der Maske),
        - soft: halbtransparente Pixel (0,05 < α < 0,95) relativ zur Fläche der Hull-Silhouette,
        - depth_std: gewichtete Standardabweichung der Tiefe pro Pixel (α > 0,5, innerhalb der
          Hull-Silhouette), Median über die Pixel, in cm. Schleier vor oder hinter der
          Oberfläche erhöhen sie.
Statische Einzelbild-Läufe (48Views_static_fNN) zählen nur auf ihrem Frame. Alle Läufe einer
Szene werden gegen den Hull aus denselben Masken (--hull-data) gemessen, jeweils in ihrem eigenen
normalisierten Koordinatensystem.

Aufruf:
    python scripts/diag_floaters.py <result_dir> [...] --frames 10 60 --out <ordner>
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # Repo
from eval_person import load_runner  # noqa: E402
from prepare_4danyone import Hull  # noqa: E402
from ma4dgs.data import transform_points  # noqa: E402
from ma4dgs.model import gaussians_at, temporal_opacity  # noqa: E402
from ma4dgs.skeleton import SkeletonPrior  # noqa: E402
from gsplat.rendering import rasterization  # noqa: E402

# Abstandsklassen (cm außerhalb des Hulls), "innen" = Mittelpunkt im Hull
BINS = [0.0, 1.0, 2.0, 5.0]
CLASSES = ["innen", "0-1cm", "1-2cm", "2-5cm", ">5cm"]
FLOATER_CM = 2.0  # ab hier zählt eine Gaußsche in der Zusammenfassung als Floater


def build_hull(data, masks: np.ndarray, dilate: int, tolerance: int, res: int):
    """Visual Hull im normalisierten Weltsystem des Laufs. masks [C, H, W] uint8 in Kamerareihenfolge."""
    cams = [{"c2w": data.camtoworlds[i].astype(np.float64), "K": data.Ks[i].astype(np.float64),
             "W": data.imsizes[i][0], "H": data.imsizes[i][1]} for i in range(len(data.cam_names))]
    hull = Hull(cams, 0.5, tolerance)
    if dilate > 0:
        k = np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8)
        masks = np.stack([cv2.dilate(m, k) for m in masks])
    m = torch.from_numpy(masks).cuda().float() / 255.0
    lo, hi = hull.box
    occ, origin, voxel = hull.carve(m, lo, hi, 96)
    nz = occ.nonzero()
    pad = 0.15 * data.meter  # 15 cm Rand, damit Abstände bis dahin exakt sind
    lo = origin + nz.min(0).values.cpu().numpy() * voxel - pad
    hi = origin + (nz.max(0).values.cpu().numpy() + 1) * voxel + pad
    occ, origin, voxel = hull.carve(m, lo, hi, res)
    # Oberflächenvoxel (wie Hull.frame_points) für die Silhouette in beliebigen Ansichten
    empty = (~occ).float()[None, None]
    k = torch.zeros((1, 1, 3, 3, 3), device="cuda")
    k[0, 0, 1, 1, :] = k[0, 0, 1, :, 1] = k[0, 0, :, 1, 1] = 1
    surface = occ & (Fn.conv3d(Fn.pad(empty, (1,) * 6, value=1.0), k)[0, 0] > 0)
    surf_pts = torch.from_numpy(origin).float().cuda() + (surface.nonzero().float() + 0.5) * voxel
    occ_np = occ.cpu().numpy()
    dist = distance_transform_edt(~occ_np).astype(np.float32) * voxel  # 0 im Hull
    return hull, {"origin": origin, "voxel": voxel, "dist": torch.from_numpy(dist).cuda(),
                  "surf": surf_pts, "n_occ": int(occ_np.sum())}


def hull_distance(h: dict, pts: torch.Tensor) -> torch.Tensor:
    """Abstand [M] (normalisierte Einheiten) der Punkte vom Hull; außerhalb des Gitters genähert."""
    dims = torch.tensor(h["dist"].shape, device=pts.device)
    origin = torch.from_numpy(h["origin"]).float().to(pts.device)
    rel = (pts - origin) / h["voxel"]
    idx = rel.floor().long()
    cl = torch.minimum(torch.maximum(idx, torch.zeros_like(idx)), dims - 1)
    d = h["dist"][cl[:, 0], cl[:, 1], cl[:, 2]]
    beyond = (rel - rel.clamp(torch.zeros_like(rel), dims.float())).norm(dim=-1) * h["voxel"]
    return d + beyond


def look_at(pos: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """c2w (OpenCV: x rechts, y unten, z vorne)."""
    f = target - pos
    f /= np.linalg.norm(f)
    x = np.cross(-up, f)
    x /= np.linalg.norm(x)
    y = np.cross(f, x)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([x, y, f], 1)
    c2w[:3, 3] = pos
    return c2w


def make_views(data, focus: np.ndarray):
    """Echte Kameras und Zwischenansichten: (Name, Gruppe, c2w, K, (W, H))."""
    c2w = data.camtoworlds.astype(np.float64)
    views = [(n, "test" if i in data.test_cams else "train", c2w[i], data.Ks[i], data.imsizes[i])
             for i, n in enumerate(data.cam_names)]
    up = -c2w[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    rel = c2w[:, :3, 3] - focus
    h = rel @ up
    radial = rel - np.outer(h, up)
    r = np.linalg.norm(radial, axis=1).mean()
    e1 = radial[0] / np.linalg.norm(radial[0])
    e2 = np.cross(up, e1)
    az = np.arctan2(radial @ e2, radial @ e1)
    heights = np.unique(np.round(h, 2))
    ring = np.argmin(np.abs(h[:, None] - heights[None]), axis=1)
    K, size = data.Ks[0], data.imsizes[0]

    def cam(a: float, hh: float) -> np.ndarray:
        pos = focus + hh * up + r * (np.cos(a) * e1 + np.sin(a) * e2)
        return look_at(pos, focus, up)

    for k in range(len(heights)):
        a = np.sort(az[ring == k])
        gaps = np.mod(np.roll(a, -1) - a, 2 * np.pi)
        for j, (ai, g) in enumerate(zip(a, gaps)):
            views.append((f"r{k}m{j:02d}", "zw_azimut", cam(ai + g / 2, h[ring == k].mean()), K, size))
    for k in range(len(heights) - 1):
        hh = 0.5 * (h[ring == k].mean() + h[ring == k + 1].mean())
        for j, ai in enumerate(np.sort(az[ring == k])):
            views.append((f"h{k}{k + 1}m{j:02d}", "zw_hoehe", cam(ai, hh), K, size))
    # Abweichung der echten Blickrichtungen vom Fokuspunkt (Kontrolle für look_at)
    to_focus = focus - c2w[:, :3, 3]
    to_focus /= np.linalg.norm(to_focus, axis=1, keepdims=True)
    dev = np.degrees(np.arccos(np.clip((to_focus * c2w[:, :3, 2]).sum(1), -1, 1)))
    return views, float(dev.max())


@torch.no_grad()
def temporal_mixing(runner, t: float, act: torch.Tensor, w: torch.Tensor, min_conf: float) -> dict:
    """Wie stark mischt Frame t Gaußsche aus anderen Zeiten, und wie weit liegen sie daneben?

    Bezug für die wahre Bewegung ist das 4DAnyone-Skelett (ma4dgs.skeleton.SkeletonPrior). Für jede
    Gaußsche wird die Skelett-Geschwindigkeit in der Mitte zwischen μₜ und t an ihrer Position zu
    diesem Zeitpunkt abgefragt (Mittelpunktregel). Fehlplatzierung zu t:
        e = |(v_Skelett − v) · (t − μₜ)|
    Nur Gaußsche mit Skelett-Konfidenz ≥ min_conf (Körper; Seil und Haare fallen weitgehend heraus).
    Gewichte: effektive Opazität σ·σ(t).
    """
    data, splats = runner.data, runner.splats
    fpu = data.frames_per_unit
    cm = 100.0 / data.meter
    mu_t = splats["times"][act].squeeze(-1)
    dt = t - mu_t
    out = {"anteil_fremd_1f": float(w[dt.abs() * fpu > 1].sum() / w.sum()),
           "anteil_fremd_3f": float(w[dt.abs() * fpu > 3].sum() / w.sum())}
    path = data.scene_dir / "skeleton" / "keypoints3d.npy"
    if not path.exists() or fpu <= 1:
        return out
    kp = np.load(path).astype(np.float64)
    names = json.loads((data.scene_dir / "skeleton" / "keypoint_names.json").read_text())
    F, K, _ = kp.shape
    kp = transform_points(data.transform, kp.reshape(-1, 3)).reshape(F, K, 3).astype(np.float32)
    skel = SkeletonPrior(kp, names, np.arange(F) / fpu, data.meter)
    v = splats["velocities"][act]
    x0 = splats["means"][act]
    v_skel = torch.zeros_like(v)
    conf = torch.zeros_like(mu_t)
    mid = torch.round((t + mu_t) / 2 * fpu).clamp(0, F - 1)
    for fr in mid.unique():
        sel = mid == fr
        tb = float(fr) / fpu
        v_skel[sel], conf[sel] = skel.query(x0[sel] + v[sel] * (tb - mu_t[sel])[:, None], tb)
    v_now, conf_now = skel.query(x0 + v * dt[:, None], t)
    keep = (conf >= min_conf) & (conf_now >= min_conf)
    to_cm = cm / fpu  # Koordinaten pro normierter Zeit -> cm pro Frame
    e = ((v_skel - v) * dt[:, None]).norm(dim=-1) * cm
    ww = w[keep].cpu().numpy()
    q = lambda x: wquant(x[keep].cpu().numpy(), ww)  # noqa: E731
    out.update({
        "anteil_konf": float(w[keep].sum() / w.sum()),
        "v_skelett_cm": q(v_now.norm(dim=-1) * to_cm),
        "v_modell_cm": q(v.norm(dim=-1) * to_cm),
        "v_diff_cm": q((v_now - v).norm(dim=-1) * to_cm),
        "versatz_cm": q(e),
        "anteil_versatz_1cm": float(w[keep & (e > 1)].sum() / w[keep].sum()),
        "anteil_versatz_3cm": float(w[keep & (e > 3)].sum() / w[keep].sum()),
    })
    return out


def wquant(x: np.ndarray, w: np.ndarray, qs=(0.5, 0.9)):
    if len(x) == 0 or w.sum() <= 0:
        return [float("nan")] * len(qs)
    o = np.argsort(x)
    c = np.cumsum(w[o])
    c /= c[-1]
    return [float(np.interp(q, c, x[o])) for q in qs]


@torch.no_grad()
def analyse(runner, offset: int, masks: np.ndarray, args, show: set):
    data, cfg, splats = runner.data, runner.cfg, runner.splats
    frame = offset + data.frame_start
    t = float(data.times[0])
    fpu = data.frames_per_unit
    cm = 100.0 / data.meter
    hull, h = build_hull(data, masks, args.hull_dilate, args.hull_tolerance, args.hull_res)
    lo, hi = hull.box
    views, look_dev = make_views(data, (np.asarray(lo) + np.asarray(hi)) / 2)

    # --- 3D: Gaußsche zum Zeitpunkt t ---
    g, act = gaussians_at(splats, t, cfg.temporal_cull)
    d_cm = hull_distance(h, g["means"]) * cm
    cls = torch.bucketize(d_cm, torch.tensor(BINS, device="cuda"), right=False)  # 0 = innen (d == 0)
    cls = torch.where(d_cm <= 0, torch.zeros_like(cls), cls.clamp(min=1))
    w = g["opacities"]
    feats = {
        "dauer_frames": (torch.exp(splats["durations"][act]).squeeze(-1) * fpu),
        "v_cm_pro_frame": splats["velocities"][act].norm(dim=-1) * runner.v_to_cm,
        "dt_frames": (t - splats["times"][act]).squeeze(-1).abs() * fpu,
        "dt_durch_s": ((t - splats["times"][act]) / torch.exp(splats["durations"][act])).squeeze(-1).abs(),
        "opazitaet": torch.sigmoid(splats["opacities"][act]),
        "sigma_t": temporal_opacity(splats, t)[act],
        "achse_cm": torch.exp(splats["scales"][act]).max(-1).values * cm,
    }
    feats = {k: v.cpu().numpy() for k, v in feats.items()}
    w_np, cls_np = w.cpu().numpy(), cls.cpu().numpy()
    total = float(w_np.sum())
    g3d = {"n_aktiv": int(act.sum()), "n_gesamt": len(act), "opazitaet_summe": total,
           "hull_voxel_cm": h["voxel"] * cm, "hull_n_voxel": h["n_occ"], "klassen": {}}
    for c, name in enumerate(CLASSES):
        sel = cls_np == c
        entry = {"anteil_opazitaet": float(w_np[sel].sum()) / max(total, 1e-12),
                 "n": int(sel.sum()), "n_sichtbar": int((sel & (w_np > 0.01)).sum())}
        for k, v in feats.items():
            entry[k] = wquant(v[sel], w_np[sel])  # gewichteter Median, 90-%-Quantil
        g3d["klassen"][name] = entry
    g3d["zeit"] = temporal_mixing(runner, t, act, w, args.min_conf)

    # --- Bild: echte Kameras und Zwischenansichten ---
    n_cls = len(CLASSES)
    onehot = Fn.one_hot(cls, n_cls).float()
    k_dil = np.ones((2 * args.margin + 1, 2 * args.margin + 1), np.uint8)
    surf = h["surf"]
    s_scale = torch.full_like(surf, 0.5 * h["voxel"])
    s_quat = torch.zeros((len(surf), 4), device="cuda")
    s_quat[:, 0] = 1
    rows, tiles = [], {}
    for name, group, c2w, K, (W, H) in views:
        c2w_t = torch.from_numpy(np.asarray(c2w, np.float32)).cuda()
        vm = torch.linalg.inv(c2w_t)[None]
        Kt = torch.from_numpy(np.asarray(K, np.float32)).cuda()[None]
        common = dict(viewmats=vm, Ks=Kt, width=W, height=H, near_plane=cfg.near_plane, far_plane=cfg.far_plane)
        rgb, alpha, _ = rasterization(means=g["means"], quats=g["quats"], scales=g["scales"],
                                      opacities=g["opacities"], colors=g["colors"],
                                      sh_degree=cfg.sh_degree, **common)
        z = (g["means"] @ vm[0, :3, :3].T + vm[0, :3, 3])[:, 2:3]
        feat = torch.cat([z, z * z, onehot, torch.zeros_like(z)], 1)  # 2 + 5 + 1 = 8 Kanäle
        aux, _, _ = rasterization(means=g["means"], quats=g["quats"], scales=g["scales"],
                                  opacities=g["opacities"], colors=feat, sh_degree=None, **common)
        sil, _, _ = rasterization(means=surf, quats=s_quat, scales=s_scale,
                                  opacities=torch.ones(len(surf), device="cuda"),
                                  colors=torch.ones((len(surf), 1), device="cuda"), sh_degree=None, **common)
        a = alpha[0, ..., 0]
        aux = aux[0]
        hs = (sil[0, ..., 0] > 0.5).cpu().numpy().astype(np.uint8)
        hs_dil = torch.from_numpy(cv2.dilate(hs, k_dil) > 0).cuda()
        hs_t = torch.from_numpy(hs > 0).cuda()
        cover = float(a.sum())
        fg = a > 0.5
        mean_z = aux[..., 0] / a.clamp(min=1e-6)
        std_z = (aux[..., 1] / a.clamp(min=1e-6) - mean_z ** 2).clamp(min=0).sqrt() * cm
        sel = fg & hs_t
        row = {
            "frame": frame, "view": name, "gruppe": group, "deckung": cover,
            "out_hull": float(a[~hs_dil].sum()) / max(cover, 1e-6),
            "soft": float(((a > 0.05) & (a < 0.95)).sum()) / max(int(hs.sum()), 1),
            "depth_std_cm": float(std_z[sel].median()) if sel.any() else float("nan"),
            "depth_std_p90_cm": float(torch.quantile(std_z[sel][::7], 0.9)) if sel.any() else float("nan"),
        }
        for c, cname in enumerate(CLASSES):
            row[f"vis_{cname}"] = float(aux[..., 2 + c].sum()) / max(cover, 1e-6)
        if group in ("train", "test"):
            ci = data.cam_names.index(name)
            gm = cv2.dilate((masks[ci] > 127).astype(np.uint8), k_dil) > 0
            row["out_mask"] = float(a[~torch.from_numpy(gm).cuda()].sum()) / max(cover, 1e-6)
        rows.append(row)

        if name in show:
            floater = aux[..., 2 + CLASSES.index("2-5cm"):2 + n_cls].sum(-1)
            over = rgb[0].clamp(0, 1) * 0.5
            over[..., 0] = (over[..., 0] + 2.0 * floater).clamp(0, 1)
            edge = torch.from_numpy(cv2.morphologyEx(hs, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0).cuda()
            over[edge] = torch.tensor([0.0, 0.8, 0.0], device="cuda")
            heat = cv2.applyColorMap((std_z.clamp(0, args.std_max) / args.std_max * 255).byte().cpu().numpy(),
                                     cv2.COLORMAP_TURBO)[..., ::-1]
            heat = torch.from_numpy(heat.copy()).cuda().float() / 255.0 * fg[..., None]
            tiles[name] = {"rgb": rgb[0].clamp(0, 1), "floater": over, "std": heat, "region": hs > 0}
            if group in ("train", "test"):  # Vorlage wie in train.py (Bild · Maske vor Schwarz)
                ci = data.cam_names.index(name)
                tiles[name]["gt"] = runner.target(ci, 0, torch.zeros((1, 3), device="cuda"))[0][0]
            tiles[name] = {k: (v if k == "region" else (v.cpu().numpy() * 255).round().astype(np.uint8))
                           for k, v in tiles[name].items()}
    return {"frame": frame, "t": t, "look_dev_deg": look_dev, "g3d": g3d, "views": rows}, tiles


def load_masks(hull_data: Path, cam_names, frame: int) -> np.ndarray:
    out = []
    for c in cam_names:
        m = cv2.imread(str(hull_data / "masks" / c / f"{frame:05d}.png"), cv2.IMREAD_GRAYSCALE)
        assert m is not None, f"Maske fehlt: {hull_data}/masks/{c}/{frame:05d}.png"
        out.append(m)
    return np.stack(out)


def write_grid(path: Path, entries: list, scale: float) -> None:
    """entries: (Beschriftung, {rgb, floater, std, region}). Zeilen = Läufe, Spalten = Darstellungen."""
    region = entries[0][1]["region"]
    ys, xs = np.nonzero(region)
    y0, y1 = max(ys.min() - 30, 0), min(ys.max() + 30, region.shape[0])
    x0, x1 = max(xs.min() - 30, 0), min(xs.max() + 30, region.shape[1])
    lines = []
    for label, tl in entries:
        cells = []
        cols = [("rgb", "RGB"), ("floater", f"rot: Gaussche >{FLOATER_CM:g} cm ausserhalb Hull"),
                ("std", "Tiefenstreuung")]
        if "gt" in tl:
            cols.append(("gt", "Vorlage"))
        for key, title in cols:
            img = tl[key][y0:y1, x0:x1]
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            head = np.zeros((26, img.shape[1], 3), np.uint8)
            cv2.putText(head, f"{label}: {title}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                        cv2.LINE_AA)
            cells += [np.concatenate([head, img], 0), np.full((img.shape[0] + 26, 4, 3), 128, np.uint8)]
        lines += [np.concatenate(cells[:-1], 1)]
        lines += [np.full((4, lines[-1].shape[1], 3), 128, np.uint8)]
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(lines[:-1], 0), cv2.COLOR_RGB2BGR))


def summarize(results: list, out: Path) -> None:
    md = ["# Floater-Diagnose", "",
          f"Floater: Mittelpunkt mehr als {FLOATER_CM:g} cm außerhalb des Visual Hull. vis = Anteil an der "
          "sichtbaren Deckung (mit Verdeckung), Mittel über die Ansichten der Gruppe. "
          "depth_std: Median pro Ansicht, dann Mittel.", "",
          "| Lauf | Frame | Gruppe | n | vis Floater % | vis 0-2 cm % | out_hull % | out_mask % | soft | depth_std cm |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        by = defaultdict(list)
        for v in r["views"]:
            by[v["gruppe"]].append(v)
        for grp in ("train", "test", "zw_azimut", "zw_hoehe"):
            vs = by.get(grp)
            if not vs:
                continue
            mean = lambda k: float(np.nanmean([v[k] for v in vs])) if k in vs[0] else float("nan")  # noqa: E731
            flo = mean("vis_2-5cm") + mean("vis_>5cm")
            near = mean("vis_0-1cm") + mean("vis_1-2cm")
            md.append(f"| {r['lauf']} | {r['frame']} | {grp} | {len(vs)} | {100 * flo:.2f} | {100 * near:.2f} | "
                      f"{100 * mean('out_hull'):.2f} | {100 * mean('out_mask'):.2f} | {mean('soft'):.3f} | "
                      f"{mean('depth_std_cm'):.2f} |")
    md += ["", "## 3D: Anteil der effektiven Opazität je Abstandsklasse", "",
           "| Lauf | Frame | n aktiv | " + " | ".join(CLASSES) + " |", "|---|---|---|" + "---|" * len(CLASSES)]
    for r in results:
        k = r["g3d"]["klassen"]
        md.append(f"| {r['lauf']} | {r['frame']} | {r['g3d']['n_aktiv']:,} | "
                  + " | ".join(f"{100 * k[c]['anteil_opazitaet']:.2f} %" for c in CLASSES) + " |")
    md += ["", "## 3D: Kennwerte je Klasse (gewichteter Median / 90-%-Quantil)", "",
           "| Lauf | Frame | Klasse | n (α>0,01) | Dauer Frames | |v| cm/Frame | |t−μₜ| Frames | |t−μₜ|/s | "
           "Opazität | σ(t) | Achse cm |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for c in CLASSES:
            e = r["g3d"]["klassen"][c]
            f = lambda k: f"{e[k][0]:.2f} / {e[k][1]:.2f}"  # noqa: E731
            md.append(f"| {r['lauf']} | {r['frame']} | {c} | {e['n_sichtbar']:,} | {f('dauer_frames')} | "
                      f"{f('v_cm_pro_frame')} | {f('dt_frames')} | {f('dt_durch_s')} | {f('opazitaet')} | "
                      f"{f('sigma_t')} | {f('achse_cm')} |")
    md += ["", "## Zeit: Mischung aus anderen Frames und Fehlplatzierung gegenüber dem Skelett", "",
           "Anteile gewichtet mit der effektiven Opazität. fremd >1f/>3f: Anteil von Gaußschen mit "
           "|t − μₜ| über 1 bzw. 3 Frames. Ab v Skelett nur Gaußsche mit Skelett-Konfidenz ≥ --min-conf "
           "(Anteil in Spalte konf). Werte: gewichteter Median / 90-%-Quantil, cm pro Frame bzw. cm.", "",
           "| Lauf | Frame | fremd >1f | fremd >3f | konf | v Skelett | v Modell | |v_Sk − v| | Versatz cm | "
           "Versatz >1 cm | Versatz >3 cm |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        z = r["g3d"].get("zeit", {})
        if "v_skelett_cm" not in z:
            continue
        f = lambda k: f"{z[k][0]:.2f} / {z[k][1]:.2f}"  # noqa: E731
        md.append(f"| {r['lauf']} | {r['frame']} | {100 * z['anteil_fremd_1f']:.1f} % | "
                  f"{100 * z['anteil_fremd_3f']:.1f} % | {100 * z['anteil_konf']:.0f} % | {f('v_skelett_cm')} | "
                  f"{f('v_modell_cm')} | {f('v_diff_cm')} | {f('versatz_cm')} | "
                  f"{100 * z['anteil_versatz_1cm']:.1f} % | {100 * z['anteil_versatz_3cm']:.1f} % |")
    (out / "summary.md").write_text("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dirs", nargs="+")
    ap.add_argument("--frames", type=int, nargs="+", default=[10, 60])
    ap.add_argument("--out", required=True)
    ap.add_argument("--hull-data", default="~/masterarbeit/data/4danyone/48Views",
                    help="Datensatz, dessen Masken (masks/camXX/NNNNN.png) den Hull festlegen")
    ap.add_argument("--hull-dilate", type=int, default=3, help="Masken vor dem Carving erweitern (Pixel)")
    ap.add_argument("--hull-tolerance", type=int, default=2, help="Kameras, die widersprechen dürfen")
    ap.add_argument("--hull-res", type=int, default=320, help="Voxel entlang der längsten Seite")
    ap.add_argument("--margin", type=int, default=3, help="Erweiterung von Hull-Silhouette und Maske (Pixel)")
    ap.add_argument("--show", nargs="*", default=["cam19", "cam40", "r1m04", "h12m09"],
                    help="Ansichten, für die Bilder geschrieben werden")
    ap.add_argument("--show-frames", type=int, nargs="*", default=[10, 60])
    ap.add_argument("--std-max", type=float, default=5.0, help="Farbskala Tiefenstreuung (cm)")
    ap.add_argument("--img-scale", type=float, default=0.5)
    ap.add_argument("--min-conf", type=float, default=0.5, help="Skelett-Konfidenz für die Zeitanalyse")
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    (out / "bilder").mkdir(parents=True, exist_ok=True)
    hull_data = Path(args.hull_data).expanduser()

    results, grid = [], defaultdict(list)
    for rd in args.result_dirs:
        rd = Path(rd).expanduser()
        label = rd.name if rd.parent.name != "st0" else f"st0/{rd.name}"
        for f in args.frames:
            runner, offset = load_runner(rd, f, f, f)
            if runner is None:
                continue
            frame = offset + runner.data.frame_start
            masks = load_masks(hull_data, runner.data.cam_names, frame)
            show = set(args.show) if frame in args.show_frames else set()
            res, tiles = analyse(runner, offset, masks, args, show)
            res["lauf"] = label
            results.append(res)
            for name, tl in tiles.items():
                grid[(frame, name)].append((label, tl))
            vs = res["views"]
            flo = np.mean([v["vis_2-5cm"] + v["vis_>5cm"] for v in vs])
            print(f"{label} Frame {frame}: {res['g3d']['n_aktiv']:,} aktiv, vis Floater {100 * flo:.2f} %, "
                  f"Hull-Voxel {res['g3d']['hull_voxel_cm']:.2f} cm, look_at-Abw. {res['look_dev_deg']:.1f}°",
                  flush=True)
            del runner
            torch.cuda.empty_cache()
    (out / "results.json").write_text(json.dumps({"args": vars(args), "results": results}, indent=1))
    summarize(results, out)
    for (frame, name), entries in grid.items():
        write_grid(out / "bilder" / f"f{frame:03d}_{name}.png", entries, args.img_scale)
    print(f"Ergebnisse: {out}/summary.md")


if __name__ == "__main__":
    main()
