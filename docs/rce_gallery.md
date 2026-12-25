# RCE & Idealized Ocean Simulation Video Gallery

This page collects idealized atmospheric Radiative-Convective Equilibrium (RCE) and oceanic double-gyre spin-up animations published on the official AOBA YouTube channel ([@aoba-esm](https://www.youtube.com/@aoba-esm)). Together they illustrate the division of labor in superparameterization (SP) and online self-distillation (OSSP), the sensitivity of emergent vortices to host mesh resolution (Glevel), direct cloud-resolving simulation without SP, and the ocean transition into an eddy-resolving regime.

---

## 1. Role Division in Superparameterization (SP) and OSSP

In standard climate configurations (`AOBA-ARM` and global `AOBA-ESM`), AOBA avoids conventional cumulus parameterizations by coupling three cooperating layers:

| Layer | Scale & Mesh | Primary Physical and Dynamical Role |
| --- | --- | --- |
| **Parent Host Atmosphere** | Hexagonal Voronoi / SCVT mesh (AG6-equivalent $\Delta x \approx 120\ \mathrm{km}$ to AG8-equivalent $\Delta x \approx 30\ \mathrm{km}$), 64 levels to 90 km | Planetary- and synoptic-scale nonhydrostatic dynamics (RK3-HEVI, Zalesak FCT), Coriolis rotation, outer vortex circulation, pressure gradients, large-scale moisture convergence, and horizontal advection. |
| **Child Embedded 3D CRM** | Doubly-periodic $24 \times 24 \times 44$ grid ($30 \times 30\ \mathrm{km}$, $\Delta x = 1.25\ \mathrm{km}$, 28 km lid) | Explicit deep, shallow, and stratocumulus nonhydrostatic updrafts and compensating subsidence, cold pools, 6-class 2-moment cloud microphysics, and 3D-TICA RRTMGP radiation. |
| **OSSP (Online Self-Distillation)** | All host columns (trained online from active teacher CRMs) | Learns subgrid convective and radiative tendencies continuously from active 3D CRM teacher cells while enforcing exact column water, moist-enthalpy, momentum, and radiative energy conservation. |

### Four-Panel Layout in `AOBA-ARM` Videos

- **Top-Left**: Host hexagonal Voronoi domain ($W = 3{,}837\ \mathrm{km}$, doubly-periodic) displaying column precipitable water (PW [mm]) and 850 hPa horizontal wind vectors. The gold hexagon marks the pinned teacher column.
- **Top-Right**: Embedded 3D nonhydrostatic CRM ($24 \times 24 \times 44$, $\Delta x = 1.25\ \mathrm{km}$) running inside the pinned host hexagon, displaying CRM column PW [mm] and mid-tropospheric convective updrafts ($w \ge 1\ \mathrm{m\ s^{-1}}$ at $z = 5.3\ \mathrm{km}$).
- **Bottom-Left**: Time series of domain-minimum surface pressure $P_{\min}$ [hPa] and maximum low-level wind speed $V_{\max}$ [m s<sup>−1</sup>], or multi-scale PW and spatial standard deviation $\sigma(\mathrm{PW})$ [mm] in the non-rotating run.
- **Bottom-Right**: 24-hour-mean radiative and surface energy balance (OLR, ASR, LHF+SHF, and $L_v P$ [W m<sup>−2</sup>]).

---

## 2. Host Resolution (Glevel) Comparison in Atmospheric RCE

All atmospheric RCE runs share the same doubly-periodic domain width ($W = 3{,}837\ \mathrm{km}$), uniform SST (300 K), constant insolation ($409.6\ \mathrm{W\ m^{-2}}$, $S_0 = 551.58\ \mathrm{W\ m^{-2}}$, $\cos\theta_z = 0.7426$), and CO<sub>2</sub> = 348 ppmv.

| Configuration | Equivalent Mesh | Spacing $\Delta x$ | Rotation | Convection Treatment | Vertical Levels & $\Delta t$ | Emergent Structure & Extremes |
| --- | --- | --- | --- | --- | --- | --- |
| **AOBA-ARM** (non-rotating) | AG6 ($32 \times 32 = 1{,}024$) | 119.9 km | $f = 0$ | SP + OSSP (1.25 km CRM) | 64 levels (90 km), 720 s | Self-aggregation: mean PW drops 51.8 to 26.4 mm, $\sigma(\mathrm{PW}) = 12.8\ \mathrm{mm}$ |
| **AOBA-ARM** (rotating) | AG6 ($32 \times 32 = 1{,}024$) | 119.9 km | $20^\circ\mathrm{N}$ | SP + OSSP (1.25 km CRM) | 64 levels (90 km), 720 s | Single spiral cyclone: $P_{\min} = 986.6\ \mathrm{hPa}$, $V_{\max} = 27.7\ \mathrm{m\ s^{-1}}$ |
| **AOBA-ARM** (rotating) | AG8 ($128 \times 128 = 16{,}384$) | 30.0 km | $20^\circ\mathrm{N}$ | SP + OSSP (1.25 km CRM) | 64 levels (90 km), 360 s | Multiple interacting cyclones: $P_{\min} = 980.4\ \mathrm{hPa}$, $V_{\max} = 34.5\ \mathrm{m\ s^{-1}}$ |
| **AOBA-RCRM** (rotating) | Direct CRM ($768 \times 768 = 589{,}824$) | 5.0 km | $20^\circ\mathrm{N}$ | **No SP (Direct nonhydrostatic)** | 48 levels (48 km), 20 s | Sharp eye & +10 K warm core: $P_{\min} = 951.8\ \mathrm{hPa}$, $V_{\max,\mathrm{sfc}} = 54.4\ \mathrm{m\ s^{-1}}$ (850 hPa: 73.1 m s<sup>−1</sup>) |

### 2.1 AG6-Equivalent ($\Delta x = 120\ \mathrm{km}$), Non-Rotating RCE ($f = 0$)

Starting from small random thermal perturbations at climate-grade AG6 host spacing ($\Delta x = 119.9\ \mathrm{km}$), convection spontaneously self-aggregates into dry subsidence regions (6.8 mm) surrounding a persistent moist convective cluster (up to 72.5 mm), drying the domain-mean PW from 51.8 to 26.4 mm ([Watch on YouTube](https://www.youtube.com/watch?v=_RohHrQmiMI)).

<div class="video-embed">
  <iframe src="https://www.youtube-nocookie.com/embed/_RohHrQmiMI?rel=0" title="AOBA-ARM (dx = 120 km) | 100-Day RCE (f = 0, SST = 300 K)" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

### 2.2 AG6-Equivalent ($\Delta x = 120\ \mathrm{km}$), Rotating RCE ($20^\circ\mathrm{N}$)

Adding constant $20^\circ\mathrm{N}$ $f$-plane rotation ($f = 4.99 \times 10^{-5}\ \mathrm{s^{-1}}$) turns self-aggregation into a spiral tropical cyclone reaching $P_{\min} = 986.6\ \mathrm{hPa}$ (Day 60.1) and $V_{\max} = 27.7\ \mathrm{m\ s^{-1}}$ (Day 84.2). Coupling the embedded 1.25 km 3D CRM via OSSP enables realistic convective organization even at ~120 km host spacing, while the coarse host grid smooths the inner eye ([Watch on YouTube](https://www.youtube.com/watch?v=DTY8tXPm7sU)).

<div class="video-embed">
  <iframe src="https://www.youtube-nocookie.com/embed/DTY8tXPm7sU?rel=0" title="AOBA-ARM (dx = 120 km) | 100-Day Rotating RCE (20N, SST = 300 K)" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

### 2.3 AG8-Equivalent ($\Delta x = 30\ \mathrm{km}$), Rotating RCE ($20^\circ\mathrm{N}$)

Refining only the host mesh by a factor of four ($128 \times 128 = 16{,}384$ hexagons, $\Delta x = 30.0\ \mathrm{km}$) while retaining the same 1.25 km embedded CRM sharpens spiral rainbands, supports multiple interacting tropical cyclones simultaneously, and deepens peak intensity to $P_{\min} = 980.4\ \mathrm{hPa}$ and $V_{\max} = 34.5\ \mathrm{m\ s^{-1}}$ ([Watch on YouTube](https://www.youtube.com/watch?v=2iP0Cj3LlOI)).

<div class="video-embed">
  <iframe src="https://www.youtube-nocookie.com/embed/2iP0Cj3LlOI?rel=0" title="AOBA-ARM (dx = 30 km) | 100-Day Rotating RCE (20N, SST = 300 K)" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

---

## 3. Direct Cloud-Resolving Simulation Without SP (`AOBA-RCRM`, $\Delta x = 5.0\ \mathrm{km}$)

Because AOBA's host atmosphere and embedded CRM share the exact same compressible nonhydrostatic Voronoi core and 6-class 2-moment microphysics, setting `enable_superparam = false` switches the same codebase directly into a regional cloud-resolving model (`AOBA-RCRM`) with zero cumulus parameterization and zero superparameterization.

The simulation below hot-starts from Day 100 of the $\Delta x = 30\ \mathrm{km}$ rotating RCE run and integrates for 11 days on a doubly-periodic $768 \times 768 = 589{,}824$ hexagonal Voronoi mesh ($\Delta x = 5.0\ \mathrm{km}$, 48 vertical levels to 48 km, $\Delta t = 20\ \mathrm{s}$). In place of an embedded CRM, the top-right panel displays the East–West vertical cross-section across the tracked rotation center (signed tangential wind $v_t$, warm-core anomaly $T'$, cloud plus precipitation mixing ratio, and secondary circulation $(u, 10w)$).

The vortex contracts into a sharp-eyed mature tropical cyclone with an upper-tropospheric warm core exceeding $+10\ \mathrm{K}$, peaking at $P_{\min} = 951.8\ \mathrm{hPa}$ (Day 5.08), low-level $V_{\max} = 54.4\ \mathrm{m\ s^{-1}}$, and 850 hPa $V_{\max} = 73.1\ \mathrm{m\ s^{-1}}$, before settling into a quasi-steady ~979 hPa state during Days 10–11 ([Watch on YouTube](https://www.youtube.com/watch?v=e8CsNhQ3_Gs)).

<div class="video-embed">
  <iframe src="https://www.youtube-nocookie.com/embed/e8CsNhQ3_Gs?rel=0" title="AOBA-RCRM (dx = 5.0 km) | 11-Day Rotating RCE (20N, SST = 300 K)" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

---

## 4. Idealized Ocean Double-Gyre Spin-Up (`AOBA-ORM`: OG7 vs. OG9)

AOBA's independent 3D $z^*$ Voronoi ocean component can likewise run in an idealized closed hexagonal basin ($W = 3{,}837\ \mathrm{km}$, uniform 4,000 m depth, 18 stretched levels, $35^\circ\mathrm{N}$ $\beta$-plane, steady zonal wind stress $\tau_0 = 0.12\ \mathrm{Pa}$, meridional SST restoring) for 10-year double-gyre spin-ups. Hallberg (2013) scale-aware Gent–McWilliams eddy parameterization (GM90) automatically attenuates $\langle R_{\mathrm{GM}} \rangle$ as the grid spacing drops below the first baroclinic deformation radius $\langle L_d \rangle = 22.2\ \mathrm{km}$.

| Configuration | Mesh Size | Spacing $\Delta x$ | $\Delta t$ | Scale-Aware $\langle R_{\mathrm{GM}} \rangle$ | Years 6–10 Mean Behavior |
| --- | --- | --- | --- | --- | --- |
| **AOBA-ORM** (OG7) | $64 \times 64$ (3,541 wet hexagons) | 60.0 km | 1,800 s | 0.876 | Eddy-parameterized regime: $\Psi_{\mathrm{sub}} \approx 56\ \mathrm{Sv}$, $\Psi_{\mathrm{pol}} \approx 53\ \mathrm{Sv}$, $U_{\max} \approx 1.24\ \mathrm{m\ s^{-1}}$ |
| **AOBA-ORM** (OG9) | $256 \times 256$ (56,407 wet hexagons) | 15.0 km | 900 s | 0.340 | Eddy-resolving regime: EKE **20.8×** higher than OG7, basin-mean $\mathrm{KE} = 2.96\ \mathrm{J\ m^{-3}}$, $U_{\max} = 2.65\ \mathrm{m\ s^{-1}}$ |

### 4.1 OG7-Equivalent ($\Delta x = 60\ \mathrm{km}$), 10-Year Double-Gyre Spin-Up

Baroclinic Rossby waves spin up subtropical ($\Psi_{\mathrm{sub}} \approx 56\ \mathrm{Sv}$) and subpolar ($\Psi_{\mathrm{pol}} \approx 53\ \mathrm{Sv}$) gyres with an intensified western boundary current ($U_{\max} \approx 1.24\ \mathrm{m\ s^{-1}}$) and warm-core recirculation cell, while dynamic Smagorinsky–Leith biharmonic viscosity and energy-neutral APVM suppress coastal $2\Delta x$ modes ([Watch on YouTube](https://www.youtube.com/watch?v=K6LMzPeZ8C0)).

<div class="video-embed">
  <iframe src="https://www.youtube-nocookie.com/embed/K6LMzPeZ8C0?rel=0" title="AOBA-ORM (dx = 60 km) | 10-Year Double-Gyre Spin-Up (35N beta-Plane)" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

### 4.2 OG9-Equivalent ($\Delta x = 15\ \mathrm{km}$), 10-Year Eddy-Resolving Double-Gyre Spin-Up

At $\Delta x = 15.0\ \mathrm{km}$ (below $\langle L_d \rangle = 22.2\ \mathrm{km}$), Hallberg (2013) automatically reduces $\langle R_{\mathrm{GM}} \rangle$ to 0.340, producing sharp western-boundary-current separation, warm- and cold-core mesoscale rings, SST eddy filaments, and $20.8\times$ higher eddy kinetic energy relative to OG7 ([Watch on YouTube](https://www.youtube.com/watch?v=H6pTNQZ4tz0)).

<div class="video-embed">
  <iframe src="https://www.youtube-nocookie.com/embed/H6pTNQZ4tz0?rel=0" title="AOBA-ORM (dx = 15 km) | 10-Year Double-Gyre Spin-Up (35N beta-Plane)" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

---

## Related Documentation

- [Performance, RCE & Coupled Climate Evaluation (`docs/performance.md`)](performance.md)
- [Mathematical Formulation — Chapter 8 (SCVT Host, 3D CRM & OSSP) & Chapter 9 (3D Ocean)](formulation.md)
- [Hands-On Tutorial (`TUTORIAL.md`)](../TUTORIAL.md)
- [Official AOBA YouTube Channel (@aoba-esm)](https://www.youtube.com/@aoba-esm)
