"""Cluster with cyclic symmetry C_n in 2D ("Zyklisches Cluster") without hpfem and without Streamlit: model, validation, job, tables, figures.

Computation: ``fem_cyclic_worker.py`` meshes one sector with ``hpfem.meshing.sector_mesh`` and solves it with ``hpfem.CyclicSymmetricScattering2D`` (hp-FEM 0.6, issue #244)
in the Python that has hpfem; this module has the model, the job document, the tables and the figures.

Conventions: 2D (x, y), the plane wave has its electric field in the plane (E perpendicular to the direction of propagation, H along z), time factor exp(-i omega t).
The structure is a set of *groups*: every group is one element (``circle``, ``rect`` or ``polygon``) at the distance ``r_nm`` from the origin and the polar angle
``phi_deg``, and the group stands for its n copies rotated by 2 pi j / n about the origin (so the structure has the symmetry by construction). The element's own frame
has its x axis along the radial direction, turned by ``angle_deg``; ``r_nm`` = 0 puts a single element in the centre (a circle, or any element when the symmetry allows).
Lengths in nm. Materials: tag 1 is the background inside the PML start radius, tag 2 the same material in the PML region (its own mesh size), tags 3... the materials of the
elements.
"""
from __future__ import annotations

import copy
import json
import math

import numpy as np

import fem_materials as fm

KIND = "cyclic"
SHAPES = {"circle": "Kreis", "rect": "Rechteck", "polygon": "Polygon"}
TAG_BG, TAG_PML, TAG_FIRST = 1, 2, 3
TAG_INSIDE = 99
DEFAULT_ELEMENT = {
    "circle": dict(radius_nm=80.0),
    "rect": dict(wx_nm=160.0, wy_nm=80.0),
    "polygon": dict(points=[[-60.0, -50.0], [70.0, 0.0], [-60.0, 50.0]]),
}


# ===================================================================================================================== model
def new_group(shape, material, r_nm=300.0):
    g = {"type": shape, "material": material, "r_nm": float(r_nm), "phi_deg": 0.0, "angle_deg": 0.0}
    g.update(copy.deepcopy(DEFAULT_ELEMENT[shape]))
    return g


def default_model():
    """Six rods and one in the centre (C_6), the library's rod cluster, 600 nm."""
    return {
        "kind": KIND, "name": "Stabcluster C6 (6 + 1 Stäbe, n = 2 + 0,1i)", "order": 6,
        "materials": {"Luft": {"type": "index", "n": 1.0, "k": 0.0}, "Stab": {"type": "index", "n": 2.0, "k": 0.1}},
        "background": "Luft",
        "groups": [dict(new_group("circle", "Stab", 300.0), radius_nm=80.0), dict(new_group("circle", "Stab", 0.0), radius_nm=100.0)],
        "domain": {"radius_nm": 2000.0, "pml_start_nm": 1000.0},
        "incidence": {"direction_deg": 21.2, "wavelength_nm": 600.0},
        "sweep": {"mode": "single", "start": 500.0, "stop": 800.0, "n": 7},
        "mesh": {"order": 2, "cells_per_wavelength": 8.0, "pml_cells_per_wavelength": 16.0},
        "convergence": {"enabled": False, "orders": [1, 2, 3]},
        "symmetry_check": {"enabled": False, "orders": []},
        "field": {"enabled": True, "half_nm": 1000.0, "resolution": 100},
        "farfield": {"enabled": True},
    }


def presets():
    base = default_model()
    out = {base["name"]: base}
    mie = copy.deepcopy(base)
    mie.update(name="Einzelner Zylinder (Mie-Probe, C6)", order=6)
    mie["materials"] = {"Luft": {"type": "index", "n": 1.0, "k": 0.0}, "Glas": {"type": "index", "n": 1.5, "k": 0.0}}
    mie["groups"] = [dict(new_group("circle", "Glas", 0.0), radius_nm=250.0)]
    mie["incidence"] = {"direction_deg": 21.2, "wavelength_nm": 2 * math.pi * 250.0 / 1.5}
    out[mie["name"]] = mie
    tri = copy.deepcopy(base)
    tri.update(name="Dreizähliges Cluster aus Dreiecken (C3)", order=3)
    tri["materials"] = {"Luft": {"type": "index", "n": 1.0, "k": 0.0}, "Si": {"type": "index", "n": 3.5, "k": 0.0}}
    tri["groups"] = [dict(new_group("polygon", "Si", 350.0), points=[[-90.0, -80.0], [100.0, 0.0], [-90.0, 80.0]])]
    tri["incidence"] = {"direction_deg": 0.0, "wavelength_nm": 1500.0}
    tri["domain"] = {"radius_nm": 3200.0, "pml_start_nm": 1800.0}
    tri["field"] = {"enabled": True, "half_nm": 1500.0, "resolution": 100}
    out[tri["name"]] = tri
    return out


def sweep_list(sw, inc):
    if sw["mode"] == "single":
        return [float(inc["wavelength_nm"])]
    return [float(round(v, 6)) for v in np.linspace(float(sw["start"]), float(sw["stop"]), max(int(sw["n"]), 1))]


def used_materials(m):
    return {m["background"]} | {g["material"] for g in m["groups"]}


def rename_material(m, old, new):
    m["materials"] = {(new if k == old else k): v for k, v in m["materials"].items()}
    if m["background"] == old:
        m["background"] = new
    for g in m["groups"]:
        if g["material"] == old:
            g["material"] = new


def ensure(m):
    """Fills keys that models of other versions lack; returns m."""
    d = default_model()
    for k, v in d.items():
        if k not in m:
            m[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and k not in ("materials",):
            for kk, vv in v.items():
                m[k].setdefault(kk, copy.deepcopy(vv))
    return m


def load_model(text):
    """Model from JSON text; foreign material entries ({"n": 1.5}) are normalised, undefined materials are refused."""
    m = ensure(json.loads(text))
    if m.get("kind") != KIND:
        raise ValueError("Das ist kein Modell des zyklischen Clusters (kind != 'cyclic').")
    m["materials"] = {k: fm.normalize_spec(v) for k, v in m["materials"].items()}
    missing = sorted(n for n in used_materials(m) if n not in m["materials"])
    if missing:
        raise ValueError(f"Nicht definierte Materialien: {', '.join(missing)}")
    return m


# ===================================================================================================================== geometry
def element_points(g, n_arc=64):
    """Outline of the element of a group in its own frame (x along the radial direction), before the rotation by angle_deg and the placement: (N, 2) [nm]."""
    t = g["type"]
    if t == "circle":
        a = np.linspace(0.0, 2 * np.pi, n_arc, endpoint=False)
        return np.column_stack([g["radius_nm"] * np.cos(a), g["radius_nm"] * np.sin(a)])
    if t == "rect":
        hx, hy = g["wx_nm"] / 2, g["wy_nm"] / 2
        return np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    pts = np.array(g["points"], dtype=float)
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, np.roll(pts, -1, axis=0)))
    return pts if area > 0 else pts[::-1]                                # counter-clockwise


def copies(m, g):
    """The outlines of the copies of a group in the plane, one (N, 2) array [nm] each (n copies, or one for a centred element)."""
    n = int(m["order"])
    base = element_points(g)
    a0 = math.radians(g["angle_deg"])
    out = []
    for j in range(1 if g["r_nm"] == 0 else n):
        th = math.radians(g["phi_deg"]) + 2 * math.pi * j / n
        c, s = math.cos(a0), math.sin(a0)
        p = base @ np.array([[c, s], [-s, c]])                            # the element turned by angle_deg in its frame
        c, s = math.cos(th), math.sin(th)
        p = p + np.array([g["r_nm"], 0.0])                                # placed at distance r on its x axis, then the whole group rotated by th
        out.append(p @ np.array([[c, s], [-s, c]]))
    return out


def extent(m, g):
    """Largest distance [nm] of a point of the group from the origin."""
    return max(float(np.hypot(p[:, 0], p[:, 1]).max()) for p in copies(m, g))


def validate(m, lam_nm=None):
    out = []
    n = int(m["order"])
    d = m["domain"]
    if n < 2:
        out.append(("error", "Die Ordnung n muss mindestens 2 sein."))
        return out
    if not m["groups"]:
        out.append(("error", "Mindestens eine Gruppe von Elementen."))
        return out
    if not (0 < d["pml_start_nm"] < d["radius_nm"]):
        out.append(("error", "Es muss gelten: 0 < Start des PML < Außenradius (zwischen beiden liegt das PML)."))
    for i, g in enumerate(m["groups"], 1):
        if g["material"] not in m["materials"]:
            out.append(("error", f"Gruppe {i}: Material „{g['material']}“ ist nicht definiert."))
        try:
            if g["r_nm"] < 0:
                out.append(("error", f"Gruppe {i}: der Abstand r darf nicht negativ sein."))
            size = {"circle": g.get("radius_nm", 1.0), "rect": min(g.get("wx_nm", 1.0), g.get("wy_nm", 1.0)), "polygon": 1.0}[g["type"]]
            if size <= 0:
                out.append(("error", f"Gruppe {i}: Maße > 0."))
                continue
            if g["type"] == "polygon" and len(g["points"]) < 3:
                out.append(("error", f"Gruppe {i}: ein Polygon braucht mindestens drei Punkte."))
                continue
            if extent(m, g) >= d["pml_start_nm"]:
                out.append(("error", f"Gruppe {i} reicht bis {extent(m, g):g} nm: die Elemente müssen innerhalb des PML-Starts ({d['pml_start_nm']:g} nm) liegen."))
            if g["r_nm"] == 0 and g["type"] != "circle" and n not in (2, 4) :
                out.append(("warning", f"Gruppe {i}: ein {SHAPES[g['type']]} in der Mitte hat nur bei passender Form die Symmetrie C{n}; sonst weist die Bibliothek das Modell ab."))
            if g["r_nm"] > 0 and g["type"] == "circle" and 2 * g["r_nm"] * math.sin(math.pi / n) <= 2 * g["radius_nm"]:
                out.append(("error", f"Gruppe {i}: benachbarte Kopien überlappen (Abstand der Mittelpunkte {2 * g['r_nm'] * math.sin(math.pi / n):g} nm ≤ Durchmesser)."))
        except (KeyError, ValueError, TypeError) as exc:
            out.append(("error", f"Gruppe {i}: Eingabe unvollständig ({exc})."))
    try:
        lams = [lam_nm] if lam_nm else sweep_list(m["sweep"], m["incidence"])
        if min(lams) <= 0:
            out.append(("error", "Die Wellenlänge muss positiv sein."))
        for lam in lams:
            for name in used_materials(m):
                if name in m["materials"]:
                    e = fm.eps_at(m["materials"][name], lam)
                    if fm.is_crystal(m["materials"][name]):
                        out.append(("error", f"Material „{name}“: anisotrope Kristalle sind hier nicht möglich."))
                    elif e.imag < -1e-12:
                        out.append(("warning", f"Im ε < 0 bei {lam:g} nm für „{name}“: bei exp(−iωt) bedeutet das Verstärkung."))
        if lams and fm.eps_at(m["materials"][m["background"]], lams[0]).imag != 0:
            out.append(("warning", "Ein verlustbehafteter Hintergrund ist mit dem PML und der Fernfeld-Auswertung nicht sinnvoll."))
    except Exception as exc:
        out.append(("error", f"Material: {exc}"))
    mesh = m["mesh"]
    if int(mesh["order"]) < 1:
        out.append(("error", "Ordnung p ≥ 1."))
    if mesh["cells_per_wavelength"] < 3:
        out.append(("warning", "Weniger als drei Zellen je Wellenlänge: das Netz löst die Welle kaum auf."))
    sc = m["symmetry_check"]
    if sc["enabled"] and not sc["orders"]:
        out.append(("warning", f"Gegenprobe: keine Ordnung k < n, die n teilt (n = {n}), gewählt."))
    return out


def divisors_below(n):
    """Orders k >= 2 with k < n that divide n: the same structure is also C_k-symmetric (the check computes it on the sector of 2 pi / k)."""
    return [k for k in range(2, int(n)) if n % k == 0]


def single_cylinder(m):
    """(radius_nm, material) if the model is exactly one centred circle (the Mie series is the reference), else None."""
    gs = m["groups"]
    if len(gs) == 1 and gs[0]["type"] == "circle" and gs[0]["r_nm"] == 0:
        return float(gs[0]["radius_nm"]), gs[0]["material"]
    return None


def job(m):
    lams = sweep_list(m["sweep"], m["incidence"])
    names = sorted(used_materials(m))
    j = dict(name=m["name"], order=int(m["order"]), groups=copy.deepcopy(m["groups"]), background=m["background"], domain=dict(m["domain"]), mesh=dict(m["mesh"]),
             direction_deg=float(m["incidence"]["direction_deg"]), wavelengths_nm=lams, materials={k: m["materials"][k] for k in names},
             farfield=bool(m["farfield"]["enabled"]), field=dict(m["field"]) if m["field"]["enabled"] else None)
    if m["convergence"]["enabled"]:
        j["convergence_orders"] = [int(o) for o in m["convergence"]["orders"]]
    if m["symmetry_check"]["enabled"]:
        j["symmetry_orders"] = [int(k) for k in m["symmetry_check"]["orders"]]
    return j


# ===================================================================================================================== tables
def spectrum_dataframe(points):
    import pandas as pd

    rows = []
    for p in points:
        r = {"λ (nm)": p["lam_nm"], "σ_sca (nm)": p["sigma_sca_nm"], "σ_abs (nm)": p["sigma_abs_nm"], "σ_ext (nm)": p["sigma_ext_nm"]}
        if p.get("sigma_far_nm") is not None:
            r["σ_sca Fernfeld (nm)"] = p["sigma_far_nm"]
            r["Δ Fernfeld (%)"] = 100 * (p["sigma_far_nm"] / p["sigma_sca_nm"] - 1)
        if p.get("mie_nm") is not None:
            r["σ_sca Mie (nm)"] = p["mie_nm"]
            r["Δ gegen Mie (%)"] = 100 * (p["sigma_sca_nm"] / p["mie_nm"] - 1)
        r.update({"Unbekannte": p["dofs"], "Teilrechnungen": p["parts"], "Faktorisierungen": p["factorisations"], "Zeit (s)": p["solve_s"]})
        rows.append(r)
    return pd.DataFrame(rows)


def convergence_dataframe(conv):
    import pandas as pd

    rows = [{"p": c["order"], "Unbekannte": c["dofs"], "σ_sca (nm)": c["sigma_sca_nm"], "σ_abs (nm)": c["sigma_abs_nm"], "Zeit (s)": c["solve_s"]} for c in conv]
    df = pd.DataFrame(rows)
    if len(df) > 1:
        ref = df.iloc[-1]
        df["Δσ_sca zur höchsten Ordnung (%)"] = 100 * (df["σ_sca (nm)"] / ref["σ_sca (nm)"] - 1)
    return df


def symmetry_dataframe(main, checks):
    """The main computation (order n) against the same structure computed on the sectors of lower symmetry C_k."""
    import pandas as pd

    rows = [{"Symmetrie": f"C{main['sector_order']} (Hauptrechnung)", "σ_sca (nm)": main["sigma_sca_nm"], "σ_abs (nm)": main["sigma_abs_nm"], "Unbekannte": main["dofs"],
             "Teilrechnungen": main["parts"], "Faktorisierungen": main["factorisations"], "Δσ_sca (%)": 0.0, "Zeit (s)": main["solve_s"]}]
    for c in checks:
        if "error" in c:
            rows.append({"Symmetrie": f"C{c['sector_order']}", "σ_sca (nm)": float("nan"), "Fehler": c["error"]})
            continue
        rows.append({"Symmetrie": f"C{c['sector_order']}", "σ_sca (nm)": c["sigma_sca_nm"], "σ_abs (nm)": c["sigma_abs_nm"], "Unbekannte": c["dofs"], "Teilrechnungen": c["parts"],
                     "Faktorisierungen": c["factorisations"], "Δσ_sca (%)": 100 * (c["sigma_sca_nm"] / main["sigma_sca_nm"] - 1), "Zeit (s)": c["solve_s"]})
    return pd.DataFrame(rows)


# ===================================================================================================================== figures
def fig_structure(m, view_sector=True):
    """Top view of the whole structure with the sector wedge, the PML start and the outer radius."""
    import matplotlib.pyplot as plt

    n, d = int(m["order"]), m["domain"]
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    names = sorted(m["materials"])
    cols = {nm: plt.cm.tab10(i % 10) for i, nm in enumerate(names)}
    for g in m["groups"]:
        try:
            for p in copies(m, g):
                ax.fill(p[:, 0], p[:, 1], color=cols.get(g["material"], "0.5"), alpha=0.55, lw=0.8, ec="k")
        except (KeyError, ValueError, TypeError):
            continue
    t = np.linspace(0, 2 * np.pi, 361)
    ax.plot(d["radius_nm"] * np.cos(t), d["radius_nm"] * np.sin(t), "k-", lw=0.8)
    ax.plot(d["pml_start_nm"] * np.cos(t), d["pml_start_nm"] * np.sin(t), "b--", lw=0.8, label="Start des PML")
    if view_sector:
        for a in (0.0, 2 * np.pi / n):
            ax.plot([0, d["radius_nm"] * np.cos(a)], [0, d["radius_nm"] * np.sin(a)], "r-", lw=1.0)
        ax.plot([], [], "r-", lw=1.0, label=f"Sektor 2π/{n}")
    inc = math.radians(m["incidence"]["direction_deg"])
    L = 0.55 * d["pml_start_nm"]
    ax.annotate("", xy=(-0.6 * d["pml_start_nm"] * math.cos(inc) + L * math.cos(inc), -0.6 * d["pml_start_nm"] * math.sin(inc) + L * math.sin(inc)),
                xytext=(-0.6 * d["pml_start_nm"] * math.cos(inc), -0.6 * d["pml_start_nm"] * math.sin(inc)), arrowprops=dict(arrowstyle="->", color="g", lw=1.5))
    ax.set_aspect("equal")
    R = d["radius_nm"] * 1.05
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title(f"C{n}: {', '.join(f'{nm}' for nm in names if nm in used_materials(m))}", fontsize=9)
    fig.tight_layout()
    return fig


def fig_spectrum(points):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6))
    lam = [p["lam_nm"] for p in points]
    ax.plot(lam, [p["sigma_sca_nm"] for p in points], "o-", ms=4, label="σ_sca")
    ax.plot(lam, [p["sigma_abs_nm"] for p in points], "s-", ms=4, label="σ_abs")
    ax.plot(lam, [p["sigma_ext_nm"] for p in points], "--", label="σ_ext")
    if any(p.get("mie_nm") for p in points):
        ax.plot(lam, [p.get("mie_nm") or np.nan for p in points], "k:", label="σ_sca Mie")
    ax.set_xlabel("Wellenlänge (nm)")
    ax.set_ylabel("Streubreite (nm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_far(npz, title=""):
    """Polar plot of the scattering width per angle, dσ/dφ (nm per rad)."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(4.8, 4.8))
    ax = fig.add_subplot(111, projection="polar")
    ax.plot(np.asarray(npz["phi"]), np.asarray(npz["dsigma"]), lw=1.5)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return fig


def fig_field(npz, m, title=""):
    """|E|²/|E₀|² over the full plane (assembled from the azimuthal orders) with the outlines of the elements."""
    import matplotlib.pyplot as plt

    f = np.asarray(npz["e2"], dtype=float)
    xs, ys = np.asarray(npz["xs"]) * 1e9, np.asarray(npz["ys"]) * 1e9
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    im = ax.pcolormesh(xs, ys, f.T, shading="auto", cmap="inferno")
    fig.colorbar(im, ax=ax, label="|E|² / |E₀|²")
    for g in m["groups"]:
        for p in copies(m, g):
            ax.plot(np.append(p[:, 0], p[0, 0]), np.append(p[:, 1], p[0, 1]), "w--", lw=0.8)
    ax.set_xlim(xs.min(), xs.max())
    ax.set_ylim(ys.min(), ys.max())
    ax.set_aspect("equal")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return fig


def fig_convergence(conv):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ps = [c["order"] for c in conv]
    ref = conv[-1]["sigma_sca_nm"]
    ax.semilogy(ps, [max(abs(c["sigma_sca_nm"] / ref - 1), 1e-16) for c in conv], "o-")
    ax.set_xticks(ps)
    ax.set_xlabel("Ordnung p")
    ax.set_ylabel("|σ_sca / σ_sca(höchste p) − 1|")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    return fig
