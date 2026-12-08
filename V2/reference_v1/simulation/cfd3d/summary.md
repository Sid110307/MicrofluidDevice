# 3D CFD of the sweat-sodium patch: Stokes flow and Na⁺ transport

Rerun from this folder with `..\env\Scripts\python.exe run.py [stage ...]`. Stages: verify, channel, reservoir, taylor, chtransient, restransient, adcheck, ring, buoyancy, headline, figures. A full run takes about 1–1.5 h on 32 cores / 32 GB.
Every number below is in `results/headline_numbers.csv` or a stage CSV.
Units are mm, s and Pa. 1 mm³ = 1 µL, so 1 Pa·s/µL = 10⁹ Pa·s/m³ = 1/60 Pa per µL/min.

## 1. Single channel (half-disc groove + circular inner channel)

| quantity | value | check |
|---|---|---|
| R, closed outer groove end → reservoir wall | **94.97 Pa·s/µL** (1.583 Pa per µL/min) | GCI 0.029 %; 5 meshes within 0.06 % |
| Hagen–Poiseuille: groove 8.25 mm (88.69) + inner channel to wall (2.13) | 90.82 | exact half-disc and circle |
| junction excess loss | 4.04 (≈ 0.38 mm of extra groove) | GCI 0.71 % |
| exit loss into reservoir | 0.11 | finest mesh |
| distributed skin inflow: p(closed end) / Q_channel | 51.58 | GCI 0.09 %; 1D + junction estimate 51.55 |
| fully developed R′ vs exact | groove 9.8e-5, inner channel 1.4e-5 | |
| wall shear stress at 0.5 µL/min total | groove 0.11, skin face 0.12, inner channel 0.035 mPa; junction edge peak 0.50 mPa (singular, grows with refinement) | |

The 3D model adds 4.6 % to the Hagen–Poiseuille resistance, almost all of it at the groove–channel junction. Re < 1e-5 even at 5 µL/min.

## 2. Ring of 40 channels (reduced model built from the 3D components)

Values are at 0.5 µL/min total. All pressures scale with Q.

| | open-area split | 270°/39 sector split |
|---|---|---|
| Q end channel / Q regular (channels 0 and 39 also drain the connector) | 2.23 | 1.40 |
| closed-end pressure, regular channel | 10.1 mPa | 10.5 mPa |
| closed-end pressure, end channel | 33.0 mPa | 18.3 mPa |
| connector midpoint (device maximum) | 46.0 mPa | 22.7 mPa |

- The pressure spread over the 20 reservoir inlets (3D, fine mesh) is 3.2 % of one channel's Δp. The reservoir is effectively isobaric, so the flow split is set by where sweat is collected, not by reservoir hydraulics.
- The device maximum pressure stays below 0.5 Pa even at 5 µL/min.

## 3. Reservoir flow

| | open top (traction-free) | wick (uniform withdrawal through the top) |
|---|---|---|
| volume with speed < 1 % of U_top = Q/A_top | 11.0 % | 0.09 % |
| volume with speed < 10 % of U_top | 36.0 % | 1.7 % |
| mean speed in recess / U_top | 0.008 | 0.31 |

- The inner channels enter through the side wall at z ≈ 0.54–0.97 mm. With an open top that inflow short-circuits to the top, and the lower reservoir and the recess are nearly stagnant.
- Reservoir model volume is 26.29 µL: reservoir + recess, plus ≈ 2.3 µL of inner-channel stubs downstream of the s = 0.45 mm cut.
- Channels + connector hold 18.70 µL. The fused device is 44.97 µL (FreeCAD: 44.99 µL); electrode pipes are excluded.

## 4. Na⁺ step 30 → 60 mM

- Transport is linear because buoyancy is not coupled, so results are given for c* = (c − 30 mM)/30 mM.
- The electrode signal is the area mean of c on the electrode faces.
- τ = V_model/Q, and a well-mixed tank (CSTR) gives t90 = 2.303 τ.

| Q total (µL/min) | 0.05 | 0.15 | 0.5 | 1.5 | 5 |
|---|---|---|---|---|---|
| τ (min) | 526 | 175 | 52.6 | 17.5 | 5.3 |
| Pe_res = Q/(π D H) | 0.38 | 1.1 | 3.8 | 11 | 38 |
| t90/τ, wick | 2.32 | 2.34 | 2.41 | 2.52 | 2.66 |
| t90/τ, open | 2.41 | 2.63 | 3.43 | 5.66 | 11.87 |
| t90 (min), step at reservoir inlets, wick | 1217 | 410 | 127 | 44 | 14 |
| t90 (min), step at reservoir inlets, open | 1267 | 461 | 180 | 99 | 62 |
| t90 (min), step at skin (channels + reservoir), wick | 1853 | 598 | 180 | 62 | 19 |
| t90 (min), step at skin, open | 1896 | 643 | 229 | 114 | 66 |
| mean age at electrode / τ, wick | 1.02 | 1.07 | 1.18 | 1.34 | 1.51 |
| mean age at electrode / τ, open | 1.06 | 1.19 | 1.60 | 2.64 | 5.39 |

- **Wick:** near-CSTR at every flow rate (t90 is 0.6–15 % above 2.303 τ).
- **Open top:** the electrode sits in fluid fed by diffusion. t90/τ grows with Q, and t90 falls only from 99 to 62 min between 1.5 and 5 µL/min. At 1.5 / 5 µL/min, 46 % / 58 % of the volume is older than 2τ.
- **Channels alone** (τ_ch = 37.7 min at 0.5 µL/min): t90/τ_ch is 2.14–2.57 for distributed skin inflow (CSTR 2.30) and 1.15–2.24 for an outer-end inlet. Pe is 0.03–2.7 based on the inner-channel radius and 2.5–253 based on the groove length.

## 5. Taylor–Aris check (straight ducts, Pe = Ua/D = 8)

D_eff comes from temporal moments and is compared with Aris (κ = 1/48 for the circle; κ = 0.015301 for the half-disc, from the 2D cell problem).

| | h = 0.045 mm | h = 0.0357 mm |
|---|---|---|
| circle, Galerkin | +0.15 % | +0.15 % |
| half-disc, Galerkin | −2.66 % | −0.39 % |
| circle, SUPG | +3.2 % | +1.9 % |
| half-disc, SUPG | −0.76 % | +2.4 % |

## 6. Buoyancy (checked afterwards, not coupled)

A 30 mM step gives Δρ = 1.26 kg/m³ (0.0419 kg/m³ per mM NaCl). The check solves the Stokes flow driven by the density field of the forced solution at t = 0.3τ and t = τ (0.5 µL/min; top u_z = 0 and shear-free; inlets closed) and compares it with the forced flow:

| buoyant / forced speed | flat (g normal to skin) | upright (g in plane) |
|---|---|---|
| volume mean, open | 8.1–9.8 | 217–237 |
| volume mean, wick | 3.9–5.5 | 108–139 |
| recess, open | 800–1000 | 7900–8200 |
| recess, wick | 25–26 | 194–234 |

- Maximum buoyant speed is 11–17 µm/s lying flat and 230–310 µm/s upright. The volume-mean forced speed is 0.4–0.7 µm/s.
- Buoyant speed is proportional to Δc. It equals the forced speed at |Δc| ≈ 3–8 mM (flat) or 0.1–0.3 mM (upright) at 0.5 µL/min, and at ten times those values at 5 µL/min.

## Model and assumptions

- **Geometry:** built in gmsh/OCC from the CAD parameters (no STEP import) with curved quadratic tetrahedra.
  - 40 half-disc grooves (radius 0.175 mm, r = 4.675–12.925 mm, 270° fan) and inclined circular inner channels (radius 0.175 mm, 35.5°).
  - 90° connector arc at r = 12.75 mm; film at r < 4.85 mm.
  - Reservoir radius 3.75 mm × 0.525 mm with a 2.25 mm × 0.05 mm recess.
  - The junction is modelled as designed (full inner-channel section).
  - Electrode pipes are plugged: their faces are no-slip walls where c is sampled.
- **Stokes:** Taylor–Hood P2/P1, μ = 0.75 mPa·s, ρ = 994 kg/m³, rigid walls, isothermal, device already filled. PARDISO direct solver up to 0.44 M DOF; MINRES with an AMG block preconditioner at 0.75 M DOF.
- **Channel:** half model. Inflow is either at the closed outer end (this defines R) or uniform along the skin face (r 4.85–12.925 mm, parabolic across the 0.35 mm face). Outflow is traction-free into a reservoir sector.
- **Reservoir:** half model about the device symmetry plane, with 20 inflows that have Poiseuille profiles and the open-area split. The top is either traction-free ("open") or uniform normal withdrawal ("wick"). The open top has 0.1 % backflow over 1.3 % of its area.
- **Transport:** P2 advection–diffusion in conservative form, SUPG, Danckwerts inflow, free outflow, variable-step BDF2, D = 1.33e-9 m²/s.
  - "Step at skin" feeds every reservoir inlet with the outlet response of a regular channel.
  - Steady mean age solves u·∇a = D∇²a + 1 with a = 0 at the inlets.
- **Ring:** 40 parallel channels using the 3D R and p_max. The connector is a half-disc arc with distributed inflow. The flow split follows collection area.

## Verification

- **2D Poiseuille (P2):** converges at O(h²), to 2.1e-4 at h/a = 0.025. κ_circle matches 1/48 to 3e-6. The half-disc nondimensional flow is 0.0743892 (f·Re = 15.767, Fanning, hydraulic diameter) and matches the exact series to 2e-6.
- **3D straight ducts** (Taylor–Hood, curved tets): R′ error ≤ 5.5e-5 at h = 0.2a.
- **Channel:** 5 meshes (6k–85k tets, 36k–444k DOF), with GCI on the 3 finest (observed order 2.4–3.4). R from dissipation is 94.971 against 94.973 from pressure drop. Flux balance is 1.4e-7.
- **Reservoir, coarse vs fine** (71k / 149k tets; 0.37 / 0.75 M DOF):
  - Inlet pressure spread changes by 0.5 %, open-top dead-volume fractions by ≤ 0.3 %, and electrode t90 by ≤ 0.04 %. Flux balance is ≤ 1.1e-7.
  - Not converged (fine-mesh values are reported): recess speed changes by −9 to −11 %, and the small wick dead-volume fractions by +10 to +15 %.
- **Transport:** mass balance ≤ 2e-6 of injected mass. Outlet mean age/τ = 1.0001–1.0004 (exact value 1). With a constant state (c_in = 1), the electrode mean stays within 4.3e-4 and the outlet within 1e-7.

## Limits and open items

1. **Buoyancy is not coupled, and it is not small** (section 6). For a 30 mM step, natural convection dominates mixing, especially in the recess. The t90 values are forced-convection values. It is not established whether buoyancy shortens t90 by stirring or traps dense fluid in the recess. The next step is a coupled Boussinesq transient.
2. **Defective CAD junctions:** the groove–channel booleans are defective in 30 of 40 channels (throat ≈ 0.2 mm wide, 0.031 mm² against 0.096 mm² designed). Their extra resistance is not computed.
3. **Electrode pipes** are assumed plugged.
4. **Diffusivity:** D = 1.33e-9 m²/s is the Na⁺ tracer value at 25 °C. Ambipolar NaCl diffusion is ≈ 1.6e-9 m²/s at 25 °C and higher at skin temperature. Diffusion-limited times (open-top recess, low Q) would shorten roughly in proportion.
5. **SUPG and mesh checks:**
   - SUPG adds about +2 % to Taylor dispersion on production-size meshes. Its half-disc error does not change monotonically with h (−0.8 → +2.4 %), and the cause is unexplained.
   - The reservoir transport mesh check covers only 0.5 µL/min; the 5 µL/min runs (Pe 38) use the coarse mesh only.
   - The constant-state test shows local errors up to 8.5 % in the inflow stubs at 5 µL/min, caused by the discrete divergence of the Taylor–Hood velocity. Electrode and outlet means still stay within 4e-4.
6. **Time step:** independence was not tested separately (BDF2, Δt ≤ τ/150 after the initial phase).
7. **Other idealisations:**
   - The ring split is a reduced model built from the 3D components, not a full-device 3D solve.
   - Skin inflow is uniform along each groove.
   - No evaporation, no gland pressure dynamics, no filling.

## Files

- **Code:** `run.py` (entry point), `cfd3d.py` (geometry, meshing, FEM), `plots.py` (figures).
- **`results/headline_numbers.csv`:** every headline number.
- **`results/` tables and data:**
  - verify_poisson2d.csv, verify_stokes3d_ducts.csv, verify_summary.json, verify_transport_constant_state.csv
  - channel_mesh_study.csv, channel_summary.json, channel_transient.csv
  - reservoir_flow.csv, reservoir_transient.csv, taylor_aris_check.csv, ring_channels.csv, ring_device.csv, buoyancy_check.csv
  - NPZ fields and time series; log_*.txt
- **VTU for ParaView** (≤ 24 MB each): channel_end, channel_skin, reservoir_open, reservoir_wick, reservoir_open_transport, reservoir_wick_transport (age and c snapshots), reservoir_buoyancy.
- **`meshes/`:** channel_h0.029, channel_h0.038, reservoir_coarse, reservoir_fine (.msh).
- **`figures/`:**
  - fig01_verification, fig02_channel_convergence, fig03_channel_pressure, fig04_channel_velocity
  - fig05_reservoir_flow, fig06_reservoir_age, fig07_concentration_snapshots, fig08_response_curves
  - fig09_channel_transport, fig10_taylor_aris, fig11_ring_distribution, fig12_buoyancy_check
- **Software:** scikit-fem 12.0.2, gmsh 4.15.2, NumPy 2.5.5, SciPy 1.18.1, pypardiso, pyamg, meshio, matplotlib, PyVista 0.49.3.
