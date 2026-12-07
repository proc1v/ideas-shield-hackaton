# ideas-shield-hackaton

Autonomous UAV interceptor simulation & guidance stack combining midcourse radar/EKF echelon climbing with optical terminal homing.

## Modules

- [`drone_simulation/`](drone_simulation/) — Tactical ENU spherical radar (`r, az, el, r_dot`), 6-state EKF / Converted KF tracker, and slalom / maneuvering target scenarios.
- [`terminal_guidance/`](terminal_guidance/) — Full 6-DoF & real `ArduPlane` QuadPlane Tailsitter (`Q_TAILSIT_ENABLE=2`) SITL closed-loop stack: `ENU <-> NED` Spherical EKF bridge, `<= 1.0 km` radar-to-optical detection handover, pluggable detector/tracker live nose-camera view (`640×512` InfiRay `9.1 mm`), 3D True PN + tailsitter axis swap, and Monte Carlo harnesses.
