# Baseline implementation provenance

These are **local algorithm-family implementations/adaptations**, not official
HEIGHT or VLM-Social-Nav releases, pretrained author checkpoints, or reproductions
of the manuscript's published comparison numbers. Keep this distinction in any
report or future table. Named aliases in the CLI identify the requested families.

| Alias | Actual implemented algorithm |
|---|---|
| SFM | Goal-velocity relaxation, exponential sensor-range obstacle forces and exponential inter-agent repulsion |
| APF | Goal attraction plus finite-range inverse-distance repulsive potential gradients |
| ORCA | 3D reciprocal velocity-obstacle planes, half-responsibility between agents, full responsibility for static LiDAR surfaces; SLSQP Euclidean velocity projection subject to speed ball and halfspaces |
| MAPPO | Shared decentralized proprioception/ray/neighbor actors, joint centralized critic over concatenated five-agent features, clipped PPO with team GAE |
| PPO+CBF | Shared PPO actor and averaged local values, with the common motor-level HO-CBF filter enabled during training |
| HEIGHT | Local HEIGHT-family interaction attention over neighbor geometry, obstacle-ray tokens and human ellipsoid tokens; shared actors and centralized critic trained with PPO |
| VLM-Social-Nav | Local semantic waypoint-scoring adaptation: genuine cached CLIP image features, newly executed CLIP text features for 26 direction captions, real MiniLM instruction-to-training-anchor similarities, ray clearance and goal alignment |

ORCA uses observed LiDAR surface samples, not privileged full obstacle geometry.
An infeasible holonomic velocity projection explicitly requests nominal braking
and increments `planner_failed_projections`; it is not labelled a safe solution.
Kinodynamic tracking and motor saturation invalidate ideal holonomic ORCA safety
guarantees. The VLM's image cache is a canonical static-scene prior, also during
stress tests; current geometry enters through LiDAR. It is not live camera video.

Every method commands the same three-dimensional acceleration residual through
an invertible nominal interface. The goal stabilizer is bounded **before** adding
the residual so requested braking can override it. The common SE(3) controller,
latent motor-envelope map, 0.02-second RK4 integration, domain randomization,
goals, termination rules and sensor observation interface are shared. Nominal
reference shaping may saturate; final QP motor commands are never clipped.

`--shield off|hocbf` switches only the identical environment-owned `HOCBFQP`.
Common-shield baseline evaluations use the full trained GLMA adapter/margin/map
snapshot, the same constraints, tolerances and gains. GLMA's component/modality
ablations retain their own coupled adapter. Baseline actors/critics do not receive
the semantic manifold; external common shielding can still receive instructions.

The exploration/calibration/pilot data are new experiments in this native RK4
benchmark, **not AirSim/Isaac or the original manuscript protocol**. No original
manuscript or supplement is edited by these tools.
