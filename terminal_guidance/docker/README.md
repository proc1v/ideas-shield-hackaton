# ArduCopter SITL (Docker + JSON 6-DoF Bridge)

To run real ArduCopter SITL alongside the custom `EolkaPhysics` 6-DoF model on macOS:

1. Start Docker via Colima:
   ```bash
   colima start --cpu 4 --memory 4
   ```

2. Build the ArduCopter SITL container:
   ```bash
   docker build -t eolka-arducopter-sitl docker/
   ```

3. Terminal 1 — start the Python JSON physics bridge (UDP 9002):
   ```bash
   .venv/bin/python -m sim.arducopter_json_bridge
   ```

4. Terminal 2 — start ArduCopter SITL container:
   ```bash
   docker run --rm -p 5760:5760 -p 14550:14550/udp eolka-arducopter-sitl
   ```

5. Terminal 3 — connect onboard `MavlinkBridge` (`tcp:127.0.0.1:5760` or `udp:127.0.0.1:14550`).
