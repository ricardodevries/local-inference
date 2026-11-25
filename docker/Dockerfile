ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ENV CUDA_DEVICE_ORDER=PCI_BUS_ID \
    TORCH_CUDA_ARCH_LIST=12.0a \
    CUTE_DSL_ARCH=sm_120a \
    NCCL_IB_DISABLE=1 \
    NCCL_P2P_LEVEL=SYS \
    NCCL_MIN_CTAS=16 \
    NCCL_MAX_CTAS=16 \
    NCCL_BUFFSIZE=2097152

# VLLM_USE_FASTOKENS=1 requires this package.
RUN uv pip install --system --no-cache fastokens==0.3.7

# FlashInfer's SM120 sparse MLA decode needs about 4.1 MiB of workspace per token on DeepSeek-V4's c128a layers at 1M context.
# A 48-token decode CUDA graph needs about 196 MiB. vLLM allocates 128 MiB, so graph capture fails with "attention workspace insufficient for resolved plan".
# 256 MiB covers decode batches up to 62 tokens. Above 64 tokens FlashInfer needs almost no workspace.
RUN python3 - <<'EOF'
import pathlib
import py_compile

import vllm

path = pathlib.Path(vllm.__file__).parent / "models/deepseek_v4/nvidia/flashinfer_sparse.py"
old = "_FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE = 128 * 1024 * 1024\n"
new = "_FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE = 256 * 1024 * 1024\n"
source = path.read_text()
if new not in source:
    assert source.count(old) == 1, f"review the workspace size in {path}"
    path.write_text(source.replace(old, new))
    py_compile.compile(str(path), doraise=True)
EOF
