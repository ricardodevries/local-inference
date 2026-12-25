FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979

ADD --checksum=sha256:42e323ca5b16674594d5176591e958c3f06c912770968f8cae5d0484741f4a03 \
    https://github.com/NVIDIA/hyperflare-inference/releases/download/v0.7.11/flare-linux-amd64.tgz /tmp/flare.tgz
RUN tar -xzf /tmp/flare.tgz -C /opt && rm /tmp/flare.tgz \
    && /opt/flare/flare --version \
    && useradd --uid 10001 --create-home --no-log-init --shell /usr/sbin/nologin flare

COPY local-inference-lab.json /opt/flare/publisher.json
USER flare
WORKDIR /home/flare
ENTRYPOINT ["/opt/flare/flare"]
