# Limits of the real-event test

All detection rates in this project come from simulated plumes. We looked for a real release that could replace them and found none that is suitable.

| Event | Why it cannot confirm the detectors |
|---|---|
| Fukushima, March–April 2011 | The only event in the RadNet archive with fission products in the air over the United States. The concentration at the stations is not known hour by hour, so there is no reference for the alarms. The frozen detectors were applied once under `docs/real_event_protocol.md`; results are in Section 4.6 of the report. |
| WIPP, February 2014 | Release of alpha emitters (Am-241, Pu-239/240). No measurable gamma signal at the RadNet station Carlsbad. |
| Ru-106 cloud, autumn 2017 | Less than 10 µBq/m³ over North America, far below the detection limit of an hourly gamma monitor. |
| Operation of US nuclear plants, 2017–2025 | No release large enough for RadNet. |

RadNet found the fallout of 2011 with air filters that collected more than 10,000 m³ of air and were measured for a day with germanium detectors. The hourly gamma monitors are made for nearby, undiluted releases, and for such a release no RadNet data exist. The performance for a real local release is therefore unknown.

Physical estimates: `scripts/compute_fukushima_physics.py`, output `data/processed/fukushima_physics_recomputation.json`. The search for events is described in `docs/real_event_feasibility.md`.
