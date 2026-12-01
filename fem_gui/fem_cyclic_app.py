"""Cluster with cyclic symmetry C_n in the FEM model builder (Streamlit), hp-FEM 0.6 (issue #244). Called from fem_app.py: ``render_cyclic(ctx)``.

Model (groups of elements and their n rotated copies), plane wave, computation with ``hpfem.meshing.sector_mesh`` and ``hpfem.CyclicSymmetricScattering2D`` (worker:
fem_cyclic_worker.py), cross sections, far field, |E|^2 on the whole plane, convergence in p and the check on sectors of lower symmetry. Model, tables and figures: fem_cyclic.py.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import streamlit as st

import fem_cyclic as fcy
import fem_run as fr
import fem_ui as ui

S = st.session_state

INFO = """
**Idee.** Hat ein Cluster die Drehsymmetrie C_n (Drehung um 2π/n um den Ursprung bildet es auf sich ab), muss nur **ein Sektor** vom Winkel 2π/n vernetzt und gerechnet werden.
Die einfallende Welle wird in ihre n **azimutalen Ordnungen** m zerlegt; jede Ordnung wird auf dem Sektor mit der Kopplung E(Rx) = e^{2πim/n} R E(x) zwischen seinen beiden
Seiten gelöst; Streuquerschnitte, Fernfeld und Feld der ganzen Ebene werden daraus zusammengesetzt. Ordnungen ohne Anregung entfallen, die Ordnungen m und n − m teilen sich eine
Faktorisierung (⌊n/2⌋ + 1 statt n; die Tabelle zeigt „Teilrechnungen“ und „Faktorisierungen“).

**Modell.** Das Cluster besteht aus **Gruppen**: jede Gruppe ist ein Element (Kreis, Rechteck, Polygon) im Abstand r vom Ursprung unter dem Polarwinkel φ und steht für seine n
um 2π/n gedrehten Kopien (die Symmetrie gilt damit von selbst). Das Element hat ein eigenes Achsenkreuz (x längs der Radialrichtung), zusätzlich um den Winkel „Drehung“ gedreht;
r = 0 setzt ein einzelnes Element in die Mitte (ein Kreis hat jede Symmetrie, andere Formen nur die passende). Der Hintergrund ist ein verlustfreies Medium; das **PML** ist
ein Radial-PML ab dem eingestellten Radius bis zum Außenradius (PEC dahinter). Die Elemente müssen innerhalb des PML-Starts liegen.

**Einfall und Polarisation.** Ebene Welle in der Ebene mit Ausbreitungsrichtung unter dem Winkel α gegen +x; das elektrische Feld liegt in der Ebene (E senkrecht zur Richtung,
H längs z), |E₀| = 1, Zeitfaktor exp(−iωt). Die Streubreiten σ (Länge in nm, 2D) sind je Einheitsamplitude: σ_sca aus dem Fluss durch eine Fläche um die Elemente, σ_abs aus der
absorbierten Leistung, σ_ext = σ_sca + σ_abs.

**Proben.** (1) Ein einzelner Kreis in der Mitte (Vorlage „Mie-Probe“): die Mie-Reihe `mie_cylinder_scattering_width` ist die Referenz. (2) **Fernfeld**: σ_sca aus dem
Fernfeld (`CyclicSymmetricFarField2D`) gegen die Fläche um die Elemente. (3) **Gegenprobe mit niedrigerer Symmetrie**: dasselbe Cluster ist auch C_k-symmetrisch für jedes k, das n
teilt; die Rechnung auf dem Sektor 2π/k (anderes Netz, mehr Unbekannte) muss das Ergebnis der Hauptrechnung bis auf den Diskretisierungsfehler reproduzieren.
(4) Konvergenz in p bei festem Netz (Zellen je Wellenlänge).

**Netz.** Gmsh (`pip install gmsh`): der Sektor wird so vernetzt, dass die Seite bei 2π/n die gedrehte Kopie der Seite bei 0 ist (Knoten für Knoten); Zellen sind gekrümmt
(Ordnung 2). Die Zellgröße folgt der Wellenlänge im Material (λ / (|n| · Zellen je Wellenlänge)), im PML feiner (eigene Zahl), sonst scheitert die Stabilität des PML.

**Grenzen.** 2D und eine Polarisation (E in der Ebene). Verlustfreie Hintergrundmedien, keine Kristalle. 3D-Cluster (Kugeln, Zylinder) und der Fall n = 1 sind hier nicht
eingebaut (die Bibliothek kann beides).
"""


def _init():
    if "cy_model" in S:
        return
    S.cy_model = copy.deepcopy(fcy.default_model())
    S.cy_ver, S.cy_proc, S.cy_dir, S.cy_msg = 0, None, None, None


def _bump():
    S.cy_ver += 1


def _num(col, label, key, value, step=10.0, lo=-1e6, hi=1e6, help=None):
    return float(col.number_input(label, lo, hi, float(value), step, key=key, format="%.6g", help=help))


def render_cyclic(ctx):
    """ctx: py, repo, work (Path), threads, lib, FEATS."""
    _init()
    st.title("FEM-Modellwerkstatt: Cluster mit zyklischer Symmetrie")
    st.caption("Drehsymmetrische Cluster in 2D auf einem Sektor gerechnet, für beliebige Einstrahlrichtung (hpfem.CyclicSymmetricScattering2D, hp-FEM 0.6).")
    if S.cy_proc is not None:
        return _running()
    work = Path(ctx["work"]) / "cyclic"
    t1, t2, t3, t4 = st.tabs(["1 Modell", "2 Rechnung", "3 Ergebnisse", "4 Info"])
    with t1:
        _tab_model(ctx)
    with t2:
        _tab_run(ctx, work)
    with t3:
        _tab_results(work)
    with t4:
        st.markdown(INFO)


def _tab_model(ctx):
    m, ver = S.cy_model, S.cy_ver
    fcy.ensure(m)
    left, right = st.columns([6, 5])
    with left:
        presets = fcy.presets()
        c = st.columns([3, 1])
        pick = c[0].selectbox("Vorlage", ["– auswählen –"] + list(presets), key="cy_preset")
        if c[1].button("Laden", key="cy_preset_load", disabled=pick.startswith("–")):
            S.cy_model = copy.deepcopy(presets[pick])
            _bump()
            st.rerun()
        c = st.columns([3, 2])
        up = c[0].file_uploader("Modell laden (JSON)", type=["json"], key="cy_upload")
        if up is not None and S.get("cy_loaded") != (up.name, up.size):
            try:
                S.cy_model = fcy.load_model(up.getvalue().decode("utf-8"))
                S.cy_loaded = (up.name, up.size)
                _bump()
                st.rerun()
            except Exception as exc:
                st.error(f"Datei nicht lesbar: {exc}")
        c[1].download_button("Modell speichern (JSON)", json.dumps(m, indent=1, ensure_ascii=False).encode("utf-8"), file_name="zyklisches_cluster.json",
                             mime="application/json", key="cy_save")
        m["name"] = st.text_input("Name", value=m["name"], key=f"cy_name_{ver}")
        m["order"] = int(st.number_input("Zähligkeit n (Symmetrie C_n)", 2, 24, int(m["order"]), key=f"cy_n_{ver}",
                                         help="Die Struktur bildet sich bei Drehung um 2π/n auf sich ab; gerechnet wird ein Sektor von 2π/n."))
        st.subheader("Materialien")
        inc, sw = m["incidence"], m["sweep"]
        ui.material_editor(m, ver, fcy.sweep_list(sw, inc)[0], fcy.used_materials(m), fcy.rename_material, _bump, prefix="cy_")
        names = list(m["materials"])
        m["background"] = st.selectbox("Hintergrund (verlustfrei)", names, index=names.index(m["background"]) if m["background"] in names else 0, key=f"cy_bg_{ver}")
        st.subheader("Gruppen von Elementen")
        st.caption("Jede Gruppe steht für n Kopien, um 2π/n gedreht. r = 0: ein einzelnes Element in der Mitte.")
        for i, g in enumerate(list(m["groups"])):
            with st.container(border=True):
                _group_editor(m, i, g, names, ver)
        c = st.columns(3)
        shape = c[0].selectbox("Neue Gruppe", list(fcy.SHAPES), format_func=fcy.SHAPES.get, key=f"cy_newshape_{ver}")
        if c[1].button("Gruppe hinzufügen", key=f"cy_addgroup_{ver}"):
            m["groups"].append(fcy.new_group(shape, next((n for n in names if n != m["background"]), names[0])))
            _bump()
            st.rerun()
        st.subheader("Gebiet")
        d = m["domain"]
        c = st.columns(2)
        d["pml_start_nm"] = _num(c[0], "Start des PML (Radius, nm)", f"cy_pml_{ver}", d["pml_start_nm"], 50.0, 10.0, 1e6, "Alle Elemente müssen innerhalb dieses Radius liegen; das Feld wird darin ausgewertet.")
        d["radius_nm"] = _num(c[1], "Außenradius (nm)", f"cy_rad_{ver}", d["radius_nm"], 50.0, 10.0, 1e6, "Das PML reicht vom Start bis hierher, dahinter eine PEC-Wand. Mehr als etwa eine Wellenlänge Dicke.")
        st.subheader("Einfall")
        c = st.columns(3)
        inc["direction_deg"] = _num(c[0], "Ausbreitungsrichtung α (°)", f"cy_dir_{ver}", inc["direction_deg"], 5.0, -360.0, 360.0, "Winkel gegen +x; E liegt in der Ebene senkrecht dazu.")
        sw["mode"] = c[1].radio("Wellenlänge", ["single", "wavelength"], index=["single", "wavelength"].index(sw["mode"]) if sw["mode"] in ("single", "wavelength") else 0,
                                format_func={"single": "ein Wert", "wavelength": "Durchlauf"}.get, key=f"cy_swm_{ver}")
        c = st.columns(3)
        if sw["mode"] == "single":
            inc["wavelength_nm"] = _num(c[0], "λ (nm)", f"cy_lam_{ver}", inc["wavelength_nm"], 10.0, 1.0, 1e5)
        else:
            sw["start"] = _num(c[0], "λ von (nm)", f"cy_swa_{ver}", sw["start"], 10.0, 1.0, 1e5)
            sw["stop"] = _num(c[1], "λ bis (nm)", f"cy_swb_{ver}", sw["stop"], 10.0, 1.0, 1e5)
            sw["n"] = int(c[2].number_input("Punkte", 2, 200, int(sw["n"]), key=f"cy_swn_{ver}"))
    with right:
        for lvl, text in fcy.validate(m):
            (st.error if lvl == "error" else st.warning)(text)
        try:
            ui.show_fig(fcy.fig_structure(m), "zyklisch_struktur.png", f"cy_struct_dl_{ver}")
        except Exception as exc:
            st.error(f"Vorschau nicht möglich: {exc}")


def _group_editor(m, i, g, names, ver):
    k = f"{ver}_{i}"
    c = st.columns([3, 3, 3, 1])
    c[0].markdown(f"**Gruppe {i + 1}: {fcy.SHAPES[g['type']]}**")
    g["material"] = c[1].selectbox("Material", names, index=names.index(g["material"]) if g["material"] in names else 0, key=f"cy_gm_{k}", label_visibility="collapsed")
    if c[3].button("✕", key=f"cy_gdel_{k}", help="Gruppe entfernen"):
        m["groups"].pop(i)
        _bump()
        st.rerun()
    c = st.columns(3)
    g["r_nm"] = _num(c[0], "Abstand r (nm)", f"cy_gr_{k}", g["r_nm"], 10.0, 0.0, 1e6, "0: einzelnes Element in der Mitte.")
    g["phi_deg"] = _num(c[1], "Polarwinkel φ (°)", f"cy_gp_{k}", g["phi_deg"], 5.0, -360.0, 360.0, "Winkel der ersten Kopie; die weiteren folgen im Abstand 2π/n.")
    g["angle_deg"] = _num(c[2], "Drehung (°)", f"cy_ga_{k}", g["angle_deg"], 5.0, -360.0, 360.0, "Drehung des Elements um seinen Mittelpunkt, gegen die Radialrichtung.")
    if g["type"] == "circle":
        g["radius_nm"] = _num(st, "Radius (nm)", f"cy_gR_{k}", g["radius_nm"], 5.0, 1.0, 1e5)
    elif g["type"] == "rect":
        c = st.columns(2)
        g["wx_nm"] = _num(c[0], "Breite längs der Radialrichtung (nm)", f"cy_gx_{k}", g["wx_nm"], 5.0, 1.0, 1e5)
        g["wy_nm"] = _num(c[1], "Breite quer dazu (nm)", f"cy_gy_{k}", g["wy_nm"], 5.0, 1.0, 1e5)
    else:
        txt = st.text_area("Eckpunkte (x, y in nm im Achsenkreuz des Elements, eine Zeile je Punkt)", value="\n".join(f"{x:g}, {y:g}" for x, y in g["points"]), key=f"cy_gpts_{k}", height=110)
        try:
            pts = [[float(v) for v in ln.replace(";", ",").split(",")[:2]] for ln in txt.splitlines() if ln.strip()]
            if all(len(p) == 2 for p in pts):
                g["points"] = pts
        except ValueError:
            st.error("Zahlenpaare „x, y“ angeben.")


def _tab_run(ctx, work):
    m, ver = S.cy_model, S.cy_ver
    errs = [t for lvl, t in fcy.validate(m) if lvl == "error"]
    for e in errs:
        st.error(e)
    me, cv, sc, fl = m["mesh"], m["convergence"], m["symmetry_check"], m["field"]
    st.subheader("Netz und Ordnung")
    c = st.columns(4)
    me["order"] = int(c[0].number_input("Ordnung p", 1, 5, int(me["order"]), key=f"cy_p_{ver}"))
    me["cells_per_wavelength"] = _num(c[1], "Zellen je Wellenlänge", f"cy_cpw_{ver}", me["cells_per_wavelength"], 1.0, 1.0, 60.0, "In der Wellenlänge im jeweiligen Material (λ / |n|).")
    me["pml_cells_per_wavelength"] = _num(c[2], "Zellen je Wellenlänge im PML", f"cy_pcpw_{ver}", me["pml_cells_per_wavelength"], 1.0, 3.0, 80.0,
                                           "Im PML feiner, sonst meldet die Bibliothek ein unterauflösendes PML (Faustregel: doppelt so fein wie außerhalb).")
    cv["enabled"] = c[3].checkbox("Konvergenzstudie in p", value=bool(cv["enabled"]), key=f"cy_cv_{ver}", help="Zusätzlich je eine Rechnung bei den genannten Ordnungen mit der ersten Wellenlänge.")
    if cv["enabled"]:
        txt = st.text_input("Ordnungen der Studie (durch Komma getrennt)", value=", ".join(str(o) for o in cv["orders"]), key=f"cy_cvo_{ver}")
        try:
            cv["orders"] = sorted({int(v) for v in txt.replace(";", ",").split(",") if v.strip()})
            if not cv["orders"] or min(cv["orders"]) < 1 or max(cv["orders"]) > 5:
                st.error("Ordnungen zwischen 1 und 5 angeben.")
                errs.append("Ordnungen")
        except ValueError:
            st.error("Ganze Zahlen angeben, z. B. 1, 2, 3.")
            errs.append("Ordnungen")
    divs = fcy.divisors_below(m["order"])
    if divs:
        sc["enabled"] = st.checkbox("Gegenprobe mit niedrigerer Symmetrie", value=bool(sc["enabled"]), key=f"cy_sc_{ver}",
                                    help="Rechnet dasselbe Cluster zusätzlich auf dem Sektor 2π/k für die gewählten k (k teilt n): anderes Netz, mehr Unbekannte, gleiches Ergebnis bis auf die Diskretisierung.")
        if sc["enabled"]:
            sc["orders"] = st.multiselect("Symmetrieordnungen k", divs, default=[k for k in sc["orders"] if k in divs] or divs, key=f"cy_sck_{ver}", format_func=lambda k: f"C{k}")
    else:
        sc["enabled"], sc["orders"] = False, []
    m["farfield"]["enabled"] = st.checkbox("Fernfeld (Streubreite je Winkel)", value=bool(m["farfield"]["enabled"]), key=f"cy_ff_{ver}",
                                           help="Auswertung mit CyclicSymmetricFarField2D; σ_sca aus dem Fernfeld ist eine zweite Probe der Streubreite.")
    fl["enabled"] = st.checkbox("Feld |E|² in der ganzen Ebene speichern", value=bool(fl["enabled"]), key=f"cy_fe_{ver}",
                                help="|E|²/|E₀|² (Gesamtfeld) auf einem Quadrat um den Ursprung, aus den azimutalen Ordnungen zusammengesetzt (Reiter 3).")
    if fl["enabled"]:
        c = st.columns(2)
        fl["half_nm"] = _num(c[0], "Halbe Kantenlänge (nm)", f"cy_fh_{ver}", min(fl["half_nm"], m["domain"]["pml_start_nm"]), 50.0, 10.0, m["domain"]["pml_start_nm"], "Höchstens bis zum PML-Start.")
        fl["resolution"] = int(c[1].number_input("Punkte je Richtung", 20, 400, int(fl["resolution"]), 10, key=f"cy_fr_{ver}"))
    lams = fcy.sweep_list(m["sweep"], m["incidence"])
    n_runs = len(lams) + len([o for o in cv["orders"] if o != me["order"]]) * bool(cv["enabled"]) + len(sc["orders"]) * bool(sc["enabled"])
    st.markdown(f"**{n_runs} Rechnung(en).** Der Sektor hat 1/n der Fläche des ganzen Gebiets; das Cluster der Vorlage (C₆, p = 2) hat etwa 18 000 Unbekannte und braucht rund eine halbe Minute.")
    if ctx["lib"].get("error"):
        st.warning("Das eingestellte Python hat kein hpfem: Rechnen geht nicht, die Vorschau schon.")
    elif not ctx["FEATS"].get("cyclic"):
        st.warning("Das eingestellte hpfem hat keine zyklische Symmetrie (`CyclicSymmetricScattering2D`, `hpfem.meshing.Sector`, `RadialPml2D`; ab hpfem 0.6).")
    elif ctx["FEATS"].get("gmsh") is False:
        st.warning("Im hpfem-Python fehlt das Modul `gmsh` (pip install gmsh): der Sektor lässt sich nicht vernetzen.")
    can = not ctx["lib"].get("error") and ctx["FEATS"].get("cyclic") and ctx["FEATS"].get("gmsh") is not False
    if st.button("Rechnen", type="primary", key="cy_run", disabled=bool(errs) or not can):
        try:
            work.mkdir(parents=True, exist_ok=True)
            (work / "job.json").write_text(json.dumps(fcy.job(m), ensure_ascii=False), encoding="utf-8")
            S.cy_proc = fr.start_worker(ctx["py"], ctx["repo"], work, int(ctx["threads"]), script="fem_cyclic_worker.py")
            S.cy_dir, S.cy_cancel, S.cy_msg = str(work), False, None
            S.cy_run_model = copy.deepcopy(m)
            st.rerun()
        except Exception as exc:
            st.error(f"Start fehlgeschlagen: {exc}")
    if S.get("cy_msg"):
        (st.success if S.cy_msg[0] == "ok" else st.error)(S.cy_msg[1] + " Die Ergebnisse stehen im Reiter 3.")
    if (work / "log.txt").is_file():
        with st.expander("Protokoll der letzten Rechnung"):
            st.code(fr.read_log(work, tail=40))


def _running():
    proc, folder = S.cy_proc, Path(S.cy_dir)
    log = fr.read_log(folder)
    st.subheader("Rechnung läuft …")
    if proc.poll() is None:
        frac, label = fr.progress_info(log)
        st.progress(frac, text=label)
        st.code("\n".join(log.splitlines()[-10:]) or "(noch keine Ausgabe)")
        if S.get("cy_cancel"):
            st.info("Abbruch angefordert: die Rechnung hält nach der laufenden Lösung an.")
        elif st.button("Abbrechen", key="cy_cancel_btn"):
            fr.request_cancel(folder)
            S.cy_cancel = True
            st.rerun()
        time.sleep(1.5)
        st.rerun()
    else:
        flags = fr.log_flags(log)
        S.cy_proc = None
        ok = proc.returncode == 0 and not flags["errors"]
        S.cy_msg = ("ok", "Abgebrochen." if flags["cancelled"] else "Fertig.") if ok else ("error", f"Beendet mit Code {proc.returncode}: " + "; ".join(flags["errors"][:3]))
        st.rerun()


def _tab_results(work):
    res_file = work / "results.json"
    if not res_file.is_file():
        st.info("Noch keine Ergebnisse: im Reiter 2 rechnen.")
        return
    res = json.loads(res_file.read_text(encoding="utf-8"))
    pts = [p for p in res["points"] if "error" not in p]
    for key in ("points", "convergence", "symmetry_check"):
        for p in res.get(key, []):
            if "error" in p:
                st.error(f"λ = {p['lam_nm']:g} nm, p = {p.get('order', '?')}, C{p.get('sector_order', '?')}: {p['error']}")
    meta = res["meta"]
    model = S.get("cy_run_model") or S.cy_model
    st.caption(f"{meta.get('name', '')} · C{meta['symmetry']}, {len(pts)} Wellenlänge(n), p = {meta.get('order')}, α = {meta['direction_deg']:g}° · hpfem {meta.get('hpfem', '?')} · Start {meta.get('started', '')}")
    if not pts:
        return
    labels = [f"{p['lam_nm']:g} nm" for p in pts]
    sub = st.tabs(["Streubreiten", "Fernfeld", "Feld", "Konvergenz", "Gegenprobe"])
    with sub[0]:
        sp = fcy.spectrum_dataframe(pts)
        if len(pts) > 1:
            ui.show_fig(fcy.fig_spectrum(pts), "zyklisch_spektrum.png", "cy_dl_spec")
        ui.table_show(sp)
        st.download_button("Tabelle (CSV)", ui.csv_bytes(sp), file_name="zyklisch_streubreiten.csv", mime="text/csv", key="cy_dl_spec_csv")
        st.caption("Streubreite σ in nm (2D) je Einheitsamplitude der einfallenden Welle. Teilrechnungen: azimutale Ordnungen mit Anregung; Faktorisierungen: Zahl der Matrixzerlegungen "
                   "(m und n − m teilen sich eine). Mie: Referenz, wenn das Modell nur ein Kreis in der Mitte ist.")
    with sub[1]:
        withf = [i for i, p in enumerate(pts) if p.get("far_file") and (work / p["far_file"]).is_file()]
        if not withf:
            st.info("Kein Fernfeld in dieser Rechnung (Reiter 2: „Fernfeld“).")
        else:
            i = withf[int(st.selectbox("Wellenlänge", range(len(withf)), format_func=lambda j: labels[withf[j]], key="cy_far_lam"))] if len(withf) > 1 else withf[0]
            ui.show_fig(fcy.fig_far(np.load(work / pts[i]["far_file"]), f"dσ/dφ, λ = {pts[i]['lam_nm']:g} nm"), "zyklisch_fernfeld.png", "cy_dl_far")
            st.caption("Streubreite je Winkel (nm pro rad), das Integral über 2π ist die Streubreite aus dem Fernfeld; die Einfallsrichtung steht in der Strukturvorschau (Reiter 1).")
    with sub[2]:
        withf = [i for i, p in enumerate(pts) if p.get("field_file") and (work / p["field_file"]).is_file()]
        for p in pts:
            if p.get("field_error"):
                st.error(f"Feld bei {p['lam_nm']:g} nm: {p['field_error']}")
        if not withf:
            st.info("Kein Feld in dieser Rechnung (Reiter 2: „Feld |E|² in der ganzen Ebene speichern“).")
        else:
            i = withf[int(st.selectbox("Wellenlänge", range(len(withf)), format_func=lambda j: labels[withf[j]], key="cy_fld_lam"))] if len(withf) > 1 else withf[0]
            ui.show_fig(fcy.fig_field(np.load(work / pts[i]["field_file"]), model, f"|E|²/|E₀|², λ = {pts[i]['lam_nm']:g} nm, α = {meta['direction_deg']:g}°"), "zyklisch_feld.png", "cy_dl_fld")
            st.caption("Gesamtfeld über die ganze Ebene, aus den azimutalen Ordnungen auf dem Sektor zusammengesetzt (kein Feld wird gespiegelt oder gedreht kopiert). Weiß gestrichelt: Elemente.")
    with sub[3]:
        conv = [c for c in res.get("convergence", []) if "error" not in c]
        if not conv:
            st.info("Keine Konvergenzstudie in dieser Rechnung (Reiter 2).")
        else:
            if len(conv) > 1:
                ui.show_fig(fcy.fig_convergence(conv), "zyklisch_konvergenz.png", "cy_dl_conv")
            ui.table_show(fcy.convergence_dataframe(conv))
            st.caption(f"Erste Wellenlänge ({pts[0]['lam_nm']:g} nm), feste Zellgrößen; die Abweichung ist auf die höchste gerechnete Ordnung bezogen.")
    with sub[4]:
        chk = res.get("symmetry_check", [])
        if not chk:
            st.info("Keine Gegenprobe in dieser Rechnung (Reiter 2: „Gegenprobe mit niedrigerer Symmetrie“, nur wenn n einen Teiler k ≥ 2 hat).")
        else:
            df = fcy.symmetry_dataframe(pts[0], chk)
            ui.table_show(df)
            ok = [c for c in chk if "error" not in c]
            if ok:
                worst = max(abs(c["sigma_sca_nm"] / pts[0]["sigma_sca_nm"] - 1) for c in ok)
                st.markdown(f"Größte Abweichung von σ_sca gegen die Hauptrechnung: **{100 * worst:.3g} %** (Diskretisierungsfehler: anderes Netz, Ordnung p gleich).")
            st.caption(f"Erste Wellenlänge ({pts[0]['lam_nm']:g} nm). Dasselbe Cluster auf dem Sektor 2π/k: bei richtiger Zerlegung und Kopplung stimmt das Ergebnis bis auf den Netzfehler überein.")
    st.download_button("Modell der Rechnung (JSON)", json.dumps(model, indent=1, ensure_ascii=False).encode("utf-8"), file_name="zyklisches_cluster_modell.json", mime="application/json",
                       key="cy_dl_model")
