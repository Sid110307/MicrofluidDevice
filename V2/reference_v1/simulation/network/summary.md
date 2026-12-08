# Sweat-Na⁺ patch: hydraulics + Na⁺ transport (network model)

Run: `..\env\Scripts\python.exe run_all.py [--mc 2000] [--workers 16]` (~90 s) → `results\*.csv` (34), `figures\*.png` (14). **Verification: 33/33 pass** (`results\verification.csv`).
Baseline: Data.tsv + MFD.FCStd geometry; 1 nL/min/gland, 150 glands/cm²; θ_resin 60°, θ_skin 80°; 33 °C, 50 % RH.

## Key findings
| Quantity | Result | Fig. |
|---|---|---|
| Sweat-path volume | **44.99 µL**: grooves 16.03, inner 4.03, connector 0.95, reservoir 23.19, recess 0.80 (CAD vs analytic < 2×10⁻⁴) | 1 |
| Dead volume before electrode contact | **35.85 µL (80 %)** | 1, 6 |
| Collection | skin-open area 1.20 cm² (18.2 % of the 6.6 cm² contact disc) → **Q = 0.18 µL/min**; 0.006–1.50 µL/min over 0.1–5 nL/min × 50–250 /cm² | 7, 8 |
| Gland capture | 18 % of glands under the patch open into a groove, 6 % straddle an edge. Lost: between grooves 32 %, under reservoir 11 %, 90° gap sector 15 %, rim 21 % | 8 |
| Fill time (supply-limited) | channels **117 min**, first electrode contact **199 min**, full **250 min**. Sweep: **24 min – 99.6 h**. Random gland layouts (Poisson count, gamma rate, CV 0.5) at 150/cm²: 166–231 min (5–95 %). At 50/cm², 24 % of grooves get no gland | 6, 7 |
| Hydraulic resistance [Pa·s/m³] | groove **8.95×10¹⁰** (1.49 Pa per µL/min; FEM half-disc f·Re 15.767); inner channel 2.55×10⁹ (incl. +20 % Dagan end correction); connector 2.15×10¹¹; 40 units in parallel **2.30×10⁹** | 2, 3 |
| Viscous pressure | max **0.016 Pa** (baseline), **0.133 Pa** (1.5 µL/min); Re ≤ 3.5×10⁻³, so entrance/inertia negligible; 25 µm skin bulge → +48 % R | 2, 3 |
| Capillary pressure | groove (composite resin/skin perimeter) **488 Pa**, **−88…947 Pa** over θr 30–90°, θs 60–100°. Pc < 0 only for θr ≳ 84° with θs ≳ 95°. Reservoir gap 133 Pa. Capillary-only groove fill 37–41 ms vs 95 min gland supply; viscous/capillary 2.7×10⁻⁴ | 4, 5 |
| Stop at inner-channel exit | burst **332 Pa** (top edge, β = 54.5°). Overcome by gland secretion pressure (2.4–2.9 kPa) at ≤ 12.5 % rate penalty. No pinning for θr < 35.5° | 4 |
| Transport regime | baseline Pe (groove radius) 0.2 → Taylor–Aris factor 1.0006. Cross-section diffusion 0.4 min (groove) and 3.5 min (reservoir gap) ≪ residence (groove 89, channel 22, reservoir 133 min). Reservoir diffusion-mixed (radial Pe 0.7) | 9 |
| Sensor step response | t10/t50/t90 = 87/207/**434 min** at 0.18 µL/min; t90 **45 min** at 1.5 and **230 h** at 0.006 µL/min. t90 ≈ 1.74 V_total/Q; ≈ 2.6 tanks in series. First sample at the electrode is 122–126 min old | 10 |
| Memory | air-only vent or sealed: flow stops when full, reading frozen at the first-fill [Na⁺]. Overflow vent, 50→80→35 mM protocol: peak 79.7 mM at 5.3 h, 61 mM at 8 h, 40 mM at 12 h | 11 |
| Sensor | Nernst 60.75 mV/dec at 33 °C (60.55–60.95 over 32–34 °C); apparent slope with Davies activity 56.86 mV/dec. K⁺ error 0.02 mM at 10 mM Na⁺ (6 mM K⁺, log K −2.5). 3σ resolution 2.3 % (1.15 mM at 50 mM). At baseline a step is resolvable at ≥31 mM after 1 h, 5.6 mM after 2 h, 1.9 mM after 4 h | 12 |
| Evaporation | **8 nL/min** via the Ø0.5 mm lid vent (20 nL/min if both electrode pipes are open) → +4.7 % [Na⁺] bias and first contact 199 → 209 min at baseline; no fill when Q ≤ E | 7 |
| Sealed device | trapped air stalls the glands after **1.15 µL** → electrode never reached; a vent is required | 4 |
| Monte Carlo (n = 2000) | p5/p50/p95: Q 0.017/0.12/0.79 µL/min; first contact 43/297/3622 min; t90 88/676/8411 min. Never fill 2.35 %; Pc < 0 in 1.35 % | 14 |
| Drivers (Spearman ρ) | times: per-gland rate −0.93, gland density −0.27. Pc: θr −0.86, θs −0.37. R: channel radius −0.82, skin intrusion +0.53. Na⁺ bias: rate −0.74, vent evaporation +0.53 | 13, 14 |

**Limiting factor: gland supply versus dead volume.** First contact ≈ 35.85 µL / Q and t90 ≈ 1.7 × 45 µL / Q. Viscous losses are 10⁴ below capillary pressure, capillary filling is about 10⁵ times faster than supply, and the electrode is never the bottleneck. The main levers are less volume upstream of the electrode (reservoir 23 µL) and more skin-open area.

## Assumptions
| Item | Value | Basis | Range explored |
|---|---|---|---|
| Geometry | Data.tsv + FCStd | **Given** (CAD check < 2×10⁻⁴) | channel radius ±25 µm, reservoir depth ±25 µm |
| Support film closing groove floor, r < 4.85 mm | 16.7 µm (ElectrodeSpaceThickness/ScaleFactor) | Given; interpretation | — |
| ExtraChannelCount = 4 | ignored (not in CAD) | Given; unused | — |
| Sweat μ, γ, ρ at 33 °C | 0.75 mPa·s, 70 mN/m, 994.7 kg/m³ | Literature (water-like) | μ 0.68–0.83, γ 60–72 |
| Na⁺ diffusivity | 1.33×10⁻⁹ m²/s | As specified (tracer, 25 °C) | to 1.9×10⁻⁹ (ambipolar NaCl, 33 °C) |
| Gland rate, density | 1 nL/min, 150 /cm² | Task ranges | 0.1–5 (log-uniform), 50–250 |
| Gland stall pressure | 2.65 kPa | Choi et al., Lab Chip 17:2572 (2017): 2.4–2.9 kPa | 40 kPa (Schulz, J Clin Invest 48:1470 (1969), as cited by Choi) |
| Resin / skin contact angle | 60° / 80° | **Assumed** | 30–90° / 60–100° |
| Lid | flat at z = 1.0 mm, resin-like wetting, central Ø0.5 × 0.5 mm vent | **Assumed** (not in CAD) | overflow / air-only / sealed / outlet at pipe openings |
| Electrode pipes | sealed by electrodes (not in sweat path); plan path approximate | Assumed | open: +20 nL/min evaporation; pipe outlet t90 +6 % |
| Skin | rigid, impermeable, no-slip, sealed, flat | Assumed | bulge 0–50 µm |
| Gland capture | uniform random pores Ø60 µm; captured if pore centre is on an open groove strip | Assumed | area margin ×0.83–1.17 |
| Environment | 33 °C, RH 50 %; diffusion-limited vent evaporation (Buck, Marrero–Mason) | Assumed + literature | RH 30–90 %, E 0–20 nL/min |
| Gland [Na⁺] vs rate | 20 + 15·q mM | **Illustrative** | — |
| Na-ISE | ideal Nernstian, Davies activity, log K_NaK −2.5, K⁺ 6 mM, σ_E 0.2 mV, no drift | Generic | log K −3…−1, K⁺ 4–8 mM |
| Start-up | dry patch; all glands start together at constant rate; gravity neglected (Bo 0.04 in reservoir) | Assumed | — |
| Model | 1D nodal network, distributed inflow; axisymmetric (r, z) finite-volume reservoir, 40 inlets smeared to a ring; inward fill-and-displace; Taylor–Aris 1D channels; representative groove unit excludes the connector | Computed | 2D vs 1D reservoir; vent vs pipe outlet |

## Caveats
1. **Wettability unknown.** Pc, the exit stop and the no-wick corner depend on unmeasured angles; measure θ on post-cured resin and of saline/sweat on skin.
2. **Lid and vent are not in the CAD and decide memory behaviour.** An overflow vent is needed for tracking; air-only freezes the reading; sealed never fills.
3. **Axisymmetric reservoir smears the 270° inlet fan.** The real front is lopsided, so first contact may come slightly earlier; volumes and V/Q lags are unaffected.
4. **About 80 % of glands under the patch are not over a groove** and are assumed lost. Lateral skin-film wicking or leakage would change capture and could mix in old sweat.
5. **Vertical orientation:** hydrostatic head (126 Pa) ≈ reservoir-gap capillarity (133 Pa), so the fill pattern may change. Trapped air, bubbles and skin deformation are not modelled.
6. **[Na⁺]–rate relation is illustrative.** D_Na⁺ is the specified tracer value; t90 is insensitive to it (|ρ| < 0.05).
7. **Generic ISE.** The resolution covers short-term noise only (no drift, conditioning, reference junction or temperature transients).
8. **Monte Carlo inputs are independent uniform/log-uniform ranges.** Percentiles show spread over the ranges, not population statistics.

## Verification (33/33)
- CAD vs analytic volumes and area ≤ 1.8×10⁻⁴.
- FEM K: circle vs π/8 3.5×10⁻⁹; half-disc vs exact series 1.3×10⁻⁷; f·Re 15.7668 vs 15.767.
- Taylor κ circle vs 1/48: 1.6×10⁻⁷.
- Network mass balance 10⁻¹⁴; groove p_max vs analytic 7.8×10⁻⁶.
- Axisymmetric Stokes pore vs Dagan: 0.3 %.
- Washburn ODE vs Lucas–Washburn: 2.4×10⁻⁴.
- 2D Na⁺ mass conservation ≤ 6×10⁻¹²; 2D vs 1D reservoir t50: 0.19 %.
- Chain mean residence = V/Q: 8×10⁻⁸; low-Pe 3-CSTR limit: 0.12 %; groove plug-flow limit: 4.6×10⁻⁵.
- Fill end time and tracer mass: exact.
- Nernst slope: matches; Davies γ vs NaCl 0.778: 0.37 %.

## Files
- **Code:** `run_all.py` (entry), `config.py`, `cad.py`, `geometry.py`, `hydraulics.py`, `capillary.py`, `fill.py`, `transport.py`, `sensor.py`, `sensitivity.py`, `plots.py`.
- **results\\:** `key_numbers`, `verification`, `geometry_*`, `cad_crosscheck`, `poisson_convergence`, `skin_intrusion`, `resistance_approximations`, `hydraulic_resistances`, `entrance_effects`, `stokes_end_correction`, `network_*`, `capillary_elements`, `washburn_fill_times`, `fill_*`, `gland_capture`, `evaporation_*`, `backpressure`, `peclet_taylor`, `step_response_lag`, `memory_protocol`, `sensor_*`, `sensitivity_tornado`, `montecarlo_*`.
- **figures\\:**
  - fig01 geometry and volumes
  - fig02 cross-section flow
  - fig03 network
  - fig04 capillary and pressure budget
  - fig05 Washburn vs supply
  - fig06 fill transient
  - fig07 fill map and evaporation
  - fig08 gland capture
  - fig09 2D reservoir
  - fig10 step response
  - fig11 memory
  - fig12 sensor
  - fig13 tornado
  - fig14 Monte Carlo
