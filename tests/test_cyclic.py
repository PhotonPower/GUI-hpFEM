"""Cluster with cyclic symmetry C_n: model, validation, job, figures (no hpfem), worker against the Mie series and the check on lower symmetry, app without exception."""
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent / "fem_gui"
sys.path.insert(0, str(HERE))

import fem_cyclic as fc  # noqa: E402


def small_cluster(**kw):
    m = copy.deepcopy(fc.default_model())
    m["mesh"].update(order=1, cells_per_wavelength=5.0, pml_cells_per_wavelength=10.0)
    m["field"].update(resolution=20)
    m.update(kw)
    return m


# ------------------------------------------------------------------------------------------------------------------ model
def test_presets_validate_and_jobs_are_json():
    for name, m in fc.presets().items():
        assert not [t for lv, t in fc.validate(m) if lv == "error"], name
        j = json.loads(json.dumps(fc.job(m)))
        assert j["order"] == m["order"] and j["wavelengths_nm"] and set(j["materials"]) == fc.used_materials(m)
    assert fc.job(fc.presets()["Einzelner Zylinder (Mie-Probe, C6)"])["groups"][0]["r_nm"] == 0.0


def test_copies_are_rotated_images_and_the_structure_is_symmetric():
    m = fc.default_model()
    g = m["groups"][0]
    cps = fc.copies(m, g)
    assert len(cps) == 6 and len(fc.copies(m, m["groups"][1])) == 1                          # six rods and the one in the centre
    c = np.array([p.mean(axis=0) for p in cps])
    assert np.allclose(np.hypot(c[:, 0], c[:, 1]), g["r_nm"]) and np.allclose(np.sort(np.mod(np.round(np.degrees(np.arctan2(c[:, 1], c[:, 0])), 6), 360)), np.arange(0, 360, 60), atol=1e-6)
    # a polygon with its own rotation: every copy is the previous one turned by 2 pi / n about the origin
    t = fc.new_group("polygon", "Stab", 300.0)
    t["angle_deg"] = 25.0
    c0 = fc.copies(dict(order=4), t)
    a = 2 * math.pi / 4
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    assert all(np.allclose(c0[j] @ R.T, c0[(j + 1) % 4]) for j in range(4))
    assert fc.extent(m, g) == pytest.approx(300.0 + 80.0, rel=1e-2)


def test_validation_errors_and_helpers():
    m = fc.default_model()
    m["domain"]["pml_start_nm"] = 300.0
    assert any("innerhalb des PML-Starts" in t for lv, t in fc.validate(m) if lv == "error")
    m = fc.default_model()
    m["groups"][0]["radius_nm"] = 200.0                                                       # neighbouring rods overlap
    assert any("überlappen" in t for lv, t in fc.validate(m) if lv == "error")
    m = fc.default_model()
    m["order"] = 1
    assert any("mindestens 2" in t for lv, t in fc.validate(m) if lv == "error")
    m = fc.default_model()
    m["groups"][0]["material"] = "Fehlt"
    assert any("nicht definiert" in t for lv, t in fc.validate(m) if lv == "error")
    assert fc.divisors_below(6) == [2, 3] and fc.divisors_below(7) == [] and fc.divisors_below(4) == [2]
    assert fc.single_cylinder(fc.presets()["Einzelner Zylinder (Mie-Probe, C6)"]) is not None and fc.single_cylinder(fc.default_model()) is None
    old = {k: v for k, v in fc.default_model().items() if k not in ("symmetry_check", "farfield")}
    assert fc.ensure(old)["symmetry_check"]["enabled"] is False
    txt = json.dumps(dict(fc.default_model(), materials={"Luft": {"n": 1.0}, "Stab": {"n": 2.0, "k": 0.1}}))
    assert fc.load_model(txt)["materials"]["Stab"]["type"] == "index"
    with pytest.raises(ValueError):
        fc.load_model(json.dumps({"kind": "xgrating"}))


def test_figures_and_tables():
    m = fc.default_model()
    assert fc.fig_structure(m).axes
    pt = dict(lam_nm=600.0, order=2, sector_order=6, dofs=100, parts=6, factorisations=4, solve_s=1.0, sigma_sca_nm=1000.0, sigma_abs_nm=200.0, sigma_ext_nm=1200.0,
              sigma_far_nm=1002.0, mie_nm=999.0)
    df = fc.spectrum_dataframe([pt, dict(pt, lam_nm=650.0)])
    assert {"σ_sca (nm)", "Δ Fernfeld (%)", "Δ gegen Mie (%)", "Faktorisierungen"} <= set(df.columns)
    assert fc.fig_spectrum([pt, dict(pt, lam_nm=650.0)]).axes
    chk = fc.symmetry_dataframe(pt, [dict(pt, sector_order=3, sigma_sca_nm=1001.0), dict(sector_order=2, error="x")])
    assert list(chk["Symmetrie"]) == ["C6 (Hauptrechnung)", "C3", "C2"] and chk["Δσ_sca (%)"].iloc[1] == pytest.approx(0.1)
    conv = [dict(pt, order=1, sigma_sca_nm=900.0), dict(pt, order=2)]
    assert fc.fig_convergence(conv).axes and len(fc.convergence_dataframe(conv)) == 2
    npz = {"phi": np.linspace(0, 2 * np.pi, 10), "dsigma": np.ones(10), "xs": np.linspace(-1e-6, 1e-6, 5), "ys": np.linspace(-1e-6, 1e-6, 5), "e2": np.ones((5, 5))}
    assert fc.fig_far(npz).axes and fc.fig_field(npz, m).axes


# ------------------------------------------------------------------------------------------------------------------ worker
def run_worker(folder, m):
    import fem_cyclic_worker as cw
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job.json").write_text(json.dumps(fc.job(m)), encoding="utf-8")
    code = cw.main([str(folder)])
    return code, json.loads((folder / "results.json").read_text(encoding="utf-8")) if (folder / "results.json").is_file() else None


@pytest.fixture(scope="module")
def hpfem_cyclic():
    h = pytest.importorskip("hpfem")
    pytest.importorskip("gmsh")
    if not all(hasattr(h, n) for n in ("CyclicSymmetricScattering2D", "RadialPml2D")):
        pytest.skip("hpfem without cyclic symmetry")
    return h


def test_single_cylinder_against_the_mie_series(tmp_path, hpfem_cyclic):
    m = copy.deepcopy(fc.presets()["Einzelner Zylinder (Mie-Probe, C6)"])
    m["mesh"].update(order=3, cells_per_wavelength=6.0, pml_cells_per_wavelength=12.0)
    m["field"].update(resolution=30)
    m["symmetry_check"] = {"enabled": True, "orders": [2, 3]}
    code, res = run_worker(tmp_path / "mie", m)
    assert code == 0 and res is not None
    p = res["points"][0]
    assert "error" not in p and p["parts"] == 6 and p["factorisations"] == 4 and p["sector_order"] == 6
    assert p["sigma_sca_nm"] == pytest.approx(p["mie_nm"], rel=2e-3)                              # the library: 2e-5 on a finer mesh
    assert p["sigma_abs_nm"] == pytest.approx(0.0, abs=1e-3 * p["sigma_sca_nm"])                  # lossless
    assert p["sigma_far_nm"] == pytest.approx(p["sigma_sca_nm"], rel=5e-3)                        # far field against the surface integral
    assert len(res["symmetry_check"]) == 2 and all("error" not in c for c in res["symmetry_check"])
    for c in res["symmetry_check"]:
        assert c["sigma_sca_nm"] == pytest.approx(p["sigma_sca_nm"], rel=2e-3), c["sector_order"]
    f = np.load(tmp_path / "mie" / p["field_file"])
    assert f["e2"].shape == (30, 30) and np.isfinite(f["e2"]).all() and f["e2"].max() > 1.0
    far = np.load(tmp_path / "mie" / p["far_file"])
    assert np.trapezoid(far["dsigma"], far["phi"]) == pytest.approx(p["sigma_far_nm"], rel=1e-6)


def test_cluster_worker_orders_cancel_and_errors(tmp_path, hpfem_cyclic):
    m = small_cluster()
    m["convergence"] = {"enabled": True, "orders": [1, 2]}
    code, res = run_worker(tmp_path / "c", m)
    assert code == 0
    p = res["points"][0]
    assert "error" not in p and p["parts"] == 6 and p["factorisations"] == 4 and p["sigma_abs_nm"] > 0 and p["sigma_ext_nm"] == pytest.approx(p["sigma_sca_nm"] + p["sigma_abs_nm"])
    assert [c["order"] for c in res["convergence"]] == [1, 2]
    # a structure without the symmetry is refused by the library: reported per point, not a crash
    bad = small_cluster()
    bad["groups"] = [dict(fc.new_group("polygon", "Stab", 0.0), points=[[-50.0, -40.0], [60.0, 0.0], [-50.0, 40.0]])]        # a triangle in the centre is not C6
    code, res = run_worker(tmp_path / "b", bad)
    assert code == 0 and "error" in res["points"][0] and "symmetric" in res["points"][0]["error"]
    # cancel
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "cancel").write_text("1")
    code, res = run_worker(tmp_path / "x", small_cluster())
    assert res["cancelled"] is True and not res["points"]


# ------------------------------------------------------------------------------------------------------------------ app
def test_app_cyclic_mode_without_exception(tmp_path):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(HERE / "fem_app.py"), default_timeout=120)
    at.session_state["app_mode"] = "cyclic"
    at.session_state["work_dir"] = str(tmp_path)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    for name in fc.presets():
        at.selectbox(key="cy_preset").select(name).run()
        [b for b in at.button if b.key == "cy_preset_load"][0].click().run()
        assert not at.exception, (name, [e.value for e in at.exception])
    ver = at.session_state["cy_ver"]
    at.number_input(key=f"cy_n_{ver}").set_value(4).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["cy_model"]["order"] == 4
