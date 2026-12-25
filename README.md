## local-inference

`local-inference` runs models on Atlantis with vLLM or NVIDIA Hyperflare (Flare).

### Installation

#### 1. Build

```shell
rustup target add x86_64-unknown-linux-musl
cargo build --locked --release --target x86_64-unknown-linux-musl
```

#### 2. Deploy

```shell
ssh ricardo@192.168.1.2 'sudo -n -u ai mkdir -p /mnt/md1/local-inference/bin /mnt/md1/.cache/huggingface'
ssh ricardo@192.168.1.2 'sudo -n -u ai sh -c "umask 077 && cat > /mnt/md1/local-inference/.env"' < .env
```

Then copy the binary and the runtime files. Repeat this after each change:

```shell
rsync -p --rsync-path='sudo -n -u ai rsync' target/x86_64-unknown-linux-musl/release/local-inference ricardo@192.168.1.2:/mnt/md1/local-inference/bin/
rsync -rt --delete --rsync-path='sudo -n -u ai rsync' config.env docker recipes templates ricardo@192.168.1.2:/mnt/md1/local-inference/
ssh ricardo@192.168.1.2 'sudo -iu ai /mnt/md1/local-inference/bin/local-inference --version'
```

### Setup

Atlantis uses `pcie_aspm=off`, `pcie_port_pm=off` and `pci=disable_acs_redir=0000:00:01.1;0000:00:01.4`.
For [Flare's PCIe checks](https://github.com/NVIDIA/hyperflare-inference/blob/v0.7.11/docs/cli-design.md#54-flare-doctor),
it also uses `iommu=pt` and `nvidia.NVreg_EnablePCIERelaxedOrderingMode=1`.
IOMMU passthrough reduces DMA isolation across the host.

After the first deploy, I ran these commands on Atlantis.

```shell
cd /mnt/md1/local-inference
sudo mkdir -p /usr/local/libexec /etc/systemd/system/docker.service.d
sudo cp templates/systemd/docker-wait-for-lan /usr/local/libexec/
sudo cp templates/systemd/docker-wait-for-lan.conf /etc/systemd/system/docker.service.d/wait-for-lan.conf
sudo cp templates/systemd/vllm-lan-firewall.service /etc/systemd/system/
sudo cp templates/tmpfiles.d/cpu-performance.conf /etc/tmpfiles.d/
sudo systemctl daemon-reload
sudo systemctl enable --now vllm-lan-firewall
sudo systemd-tmpfiles --create /etc/tmpfiles.d/cpu-performance.conf
```
