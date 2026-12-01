"""Worker for the cluster with cyclic symmetry C_n (hp-FEM 0.6, issue #244): runs in the Python that has hpfem, called by the app.

    python fem_cyclic_worker.py <job folder>

Reads <folder>/job.json (fem_cyclic.job). Per wavelength: the sector of angle 2 pi / n is meshed with ``hpfem.meshing.sector_mesh`` (Gmsh; the side at 2 pi / n is the rotated copy
of the side at 0 node by node) and solved with ``hpfem.CyclicSymmetricScattering2D`` in a radial PML: the plane wave is split into its n azimuthal orders (orders without
excitation are skipped, the orders m and n - m share one factorisation), and cross sections, the far field and |E|^2 on the whole plane are put together from them. Then, if the
job asks for it, the convergence study in the polynomial order and the check on the sectors of lower symmetry C_k (k divides n; the same structure, a different mesh) at the first
wavelength. Writes <folder>/results.json after every solve and log lines on stdout (PROGRESS i/n, ERROR ..., CANCELLED, DONE). Cancellation: the file <folder>/cancel, checked
between the solves (one solve cannot be interrupted).

Units: nm in the job, metres in hpfem. Plane wave along (cos a, sin a), E = (-sin a, cos a) (in the plane, |E0| = 1), time factor exp(-i omega t).
"""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fem_cyclic as fc  # noqa: E402
import fem_materials as fm  # noqa: E402

NM = 1e-9
FAR_POINTS = 361


def say(*a):
    print(*a, flush=True)


def tags_of(job):
    """{material name: tag}: the background has tag 1 (and 2 in the PML region), the other materials 3, 4, ... in alphabetical order."""
    others = sorted(n for n in job["materials"] if n != job["background"])
    return {job["background"]: fc.TAG_BG, **{n: fc.TAG_FIRST + i for i, n in enumerate(others)}}


def circle_centres(job, g):
    n = job["order"]
    out = []
    for j in range(1 if g["r_nm"] == 0 else n):
        th = math.radians(g["phi_deg"]) + 2 * math.pi * j / n
        out.append((g["r_nm"] * math.cos(th), g["r_nm"] * math.sin(th)))
    return out


def build_sector(h, meshing, job, tag_of, order):
    shapes = []
    model = dict(order=job["order"])
    for g in job["groups"]:
        tag = tag_of[g["material"]]
        if g["type"] == "circle":
            for cx, cy in circle_centres(job, g):
                shapes.append(meshing.Shape("ellipse", tag, dict(x=cx * NM, y=cy * NM, rx=g["radius_nm"] * NM, ry=g["radius_nm"] * NM)))
        else:
            for pts in fc.copies(model, g):
                shapes.append(meshing.Shape("polygon", tag, dict(points=[(float(x) * NM, float(y) * NM) for x, y in pts])))
    d = job["domain"]
    return meshing.Sector(order=int(order), radius=d["radius_nm"] * NM, shapes=shapes, rings=[(d["pml_start_nm"] * NM, fc.TAG_BG)], background_tag=fc.TAG_PML)


def solve_point(h, meshing, job, lam_nm, p, order, field_folder=None, index=0, want_far=False):
    """One wavelength on the sector of C_order (order = n for the main computation). Returns the result dict."""
    tag_of = tags_of(job)
    k0 = 2 * math.pi / (lam_nm * NM)
    me = job["mesh"]
    eps = {name: complex(fm.eps_at(spec, lam_nm)) for name, spec in job["materials"].items()}
    bg_n = abs(complex(eps[job["background"]])) ** 0.5
    sizes = {fc.TAG_BG: lam_nm * NM / (bg_n * me["cells_per_wavelength"]), fc.TAG_PML: lam_nm * NM / (bg_n * me["pml_cells_per_wavelength"])}
    for name, tag in tag_of.items():
        if tag >= fc.TAG_FIRST:
            sizes[tag] = lam_nm * NM / (max(abs(eps[name]) ** 0.5, 1.0) * me["cells_per_wavelength"])
    t0 = time.time()
    sector = build_sector(h, meshing, job, tag_of, order)
    mesh, sym = meshing.sector_mesh(sector, sizes)
    t_mesh = time.time() - t0
    d = job["domain"]
    setup = h.ScatteringSetup2D()
    setup.omega = k0 * h.constants.c0
    setup.materials.set(fc.TAG_BG, h.Material(eps[job["background"]], 1.0))
    setup.materials.set(fc.TAG_PML, h.Material(eps[job["background"]], 1.0))
    for name, tag in tag_of.items():
        if tag >= fc.TAG_FIRST:
            setup.materials.set(tag, h.Material(eps[name], 1.0))
    a = math.radians(job["direction_deg"])
    setup.incident = h.plane_wave([-math.sin(a), math.cos(a)], k0 * np.array([math.cos(a), math.sin(a)]))
    setup.formulation = h.Formulation.SCATTERED_FIELD
    setup.pml = h.RadialPml2D([0.0, 0.0], d["pml_start_nm"] * NM, (d["radius_nm"] - d["pml_start_nm"]) * NM, k0, 1.0, h.PmlProfile(2, 1e-10))
    setup.pec_tags = [h.DISC_BOUNDARY]
    nd = h.NedelecDofMap2D(mesh, int(p))
    problem = h.CyclicSymmetricScattering2D(nd, setup, sym)
    t1 = time.time()
    sol = problem.solve()
    t_solve = time.time() - t1
    cp = mesh.copy()                                                         # one surface around all element cells (several material tags)
    inside = {t for t in tag_of.values() if t >= fc.TAG_FIRST}
    for c in range(cp.num_cells):
        if int(cp.cell_tag(c)) in inside:
            cp.set_cell_tag(c, fc.TAG_INSIDE)
    surf = h.Surface2D.around_cells(cp, fc.TAG_INSIDE)
    cs = problem.cross_sections(sol, surf, 1.0)
    out = dict(lam_nm=float(lam_nm), order=int(p), sector_order=int(order), cells=int(mesh.num_cells), dofs=int(nd.num_dofs), parts=int(problem.num_parts),
               factorisations=int(problem.num_factorisations), mesh_s=float(t_mesh), solve_s=float(t_solve), sigma_sca_nm=float(cs.scattering / NM),
               sigma_abs_nm=float(cs.absorption / NM), sigma_ext_nm=float(cs.extinction / NM))
    cyl = fc.single_cylinder(dict(groups=job["groups"]))
    if cyl is not None:
        e = eps[cyl[1]]
        if abs(e.imag) < 1e-12 and e.real > 0 and abs(eps[job["background"]] - 1.0) < 1e-12:
            out["mie_nm"] = float(h.mie_cylinder_scattering_width(k0, cyl[0] * NM, math.sqrt(e.real)) / NM)
    if want_far:
        try:
            far = h.CyclicSymmetricFarField2D(problem, sol, surf, 8)
            phi = np.linspace(0.0, 2 * np.pi, FAR_POINTS)
            f2 = np.array([np.sum(np.abs(np.asarray(far.pattern([math.cos(t), math.sin(t)]))) ** 2) for t in phi])
            sig = float(far.scattering_cross_section(1.0)) / NM
            norm = np.trapezoid(f2, phi)
            out["sigma_far_nm"] = sig
            if field_folder is not None:
                np.savez_compressed(field_folder / f"far_{index}.npz", phi=phi, dsigma=f2 * (sig / norm if norm > 0 else 0.0))
                out["far_file"] = f"far_{index}.npz"
        except Exception as exc:
            say(f"ERROR Fernfeld: {exc}")
            out["far_error"] = str(exc)
    if field_folder is not None and job.get("field"):
        try:
            fl = job["field"]
            n = max(int(fl["resolution"]), 20)
            xs = np.linspace(-fl["half_nm"] * NM, fl["half_nm"] * NM, n)
            X, Y = np.meshgrid(xs, xs, indexing="ij")
            e = problem.field(sol, h.PointLocator2D(mesh), np.stack([X.ravel(), Y.ravel()], axis=1))
            e2 = np.sum(np.abs(e) ** 2, axis=1).reshape(X.shape)
            np.savez_compressed(field_folder / f"field_{index}.npz", xs=xs, ys=xs, e2=e2)
            out["field_file"] = f"field_{index}.npz"
        except Exception as exc:
            say(f"ERROR Feld: {exc}")
            out["field_error"] = str(exc)
    return out


def main_run(folder):
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    import hpfem
    from hpfem import meshing
    hpfem.set_log_level("warn")
    me = job["mesh"]
    n = int(job["order"])
    lams = [float(v) for v in job["wavelengths_nm"]]
    conv = [int(o) for o in job.get("convergence_orders", []) if int(o) != int(me["order"])]
    checks = [int(k) for k in job.get("symmetry_orders", []) if 2 <= int(k) < n and n % int(k) == 0]
    steps = [("main", i) for i in range(len(lams))] + [("conv", o) for o in conv] + [("sym", k) for k in checks]
    say(f"hpfem {getattr(hpfem, '__version__', '?')}, C{n}, {len(lams)} Wellenlänge(n), p = {me['order']}" + (f", Konvergenzstudie p = {conv}" if conv else "")
        + (f", Gegenprobe C{checks}" if checks else ""))
    out = dict(meta=dict(name=job.get("name", ""), started=time.strftime("%Y-%m-%d %H:%M:%S"), hpfem=str(getattr(hpfem, "__version__", "?")), order=int(me["order"]),
                         symmetry=n, direction_deg=job["direction_deg"]), points=[], convergence=[], symmetry_check=[])
    path = folder / "results.json"

    def flush():
        path.write_text(json.dumps(out, default=float), encoding="utf-8")

    for i, (kind, v) in enumerate(steps):
        if (folder / "cancel").exists():
            say("CANCELLED")
            out["cancelled"] = True
            flush()
            return 0
        lam = lams[v] if kind == "main" else lams[0]
        p = int(me["order"]) if kind != "conv" else v
        sec = n if kind != "sym" else v
        label = {"main": "", "conv": " (Konvergenzstudie)", "sym": f" (Gegenprobe C{v})"}[kind]
        say(f"PROGRESS {i + 1}/{len(steps)} lambda = {lam:.3f} nm, p = {p}{label}")
        bucket = {"main": out["points"], "conv": out["convergence"], "sym": out["symmetry_check"]}[kind]
        try:
            res = solve_point(hpfem, meshing, job, lam, p, sec, folder if kind == "main" else None, v if kind == "main" else 0, want_far=kind == "main" and job.get("farfield", False))
            res["index"] = v if kind == "main" else None
            bucket.append(res)
            say(f"  {res['solve_s']:.1f} s, {res['dofs']} Unbekannte, {res['parts']} Teile / {res['factorisations']} Faktorisierungen: σ_sca = {res['sigma_sca_nm']:.4f} nm, "
                f"σ_abs = {res['sigma_abs_nm']:.4f} nm")
        except Exception as exc:
            say(f"ERROR lambda = {lam:g} nm, p = {p}{label}: {type(exc).__name__}: {exc}")
            say(traceback.format_exc())
            bucket.append(dict(lam_nm=lam, order=p, sector_order=sec, error=f"{type(exc).__name__}: {exc}"))
        out["convergence"].sort(key=lambda c: c.get("order", 0))
        flush()
    if conv and out["points"] and "error" not in out["points"][0] and int(me["order"]) in [int(o) for o in job.get("convergence_orders", [])]:
        out["convergence"].append(dict(out["points"][0]))
        out["convergence"].sort(key=lambda c: c.get("order", 0))
        flush()
    say("DONE")
    return 0


def main(argv=None) -> int:
    argv = list(argv or sys.argv[1:])
    if not argv:
        print(__doc__)
        return 2
    return main_run(Path(argv[0]))


if __name__ == "__main__":
    raise SystemExit(main())
