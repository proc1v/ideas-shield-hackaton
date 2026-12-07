FROM radarku/ardupilot-sitl:latest

WORKDIR /ardupilot
COPY params/eolka_arducopter.parm /ardupilot/eolka_arducopter.parm

EXPOSE 5760/tcp 14550/udp 9002/udp

ENTRYPOINT ["/ardupilot/build/sitl/bin/arducopter", \
            "--model", "JSON:host.docker.internal:9002", \
            "--defaults", "/ardupilot/eolka_arducopter.parm", \
            "--serial0", "tcp:0.0.0.0:5760"]
