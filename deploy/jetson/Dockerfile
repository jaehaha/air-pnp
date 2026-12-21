# syntax=docker/dockerfile:1
# air-pnp on Jetson Orin Nano (JetPack 6, L4T r36.x, arm64). Build on the Jetson from the repo root:
#   docker compose -f deploy/jetson/docker-compose.yml build
# Base: jetson-containers PyTorch for L4T r36.4 on Ubuntu 24.04 (Python 3.12, which LeRobot 0.5.1 needs; torch 2.7
# >= LeRobot's minimum). Tags checked on Docker Hub (dustynv/pytorch): 2.7-r36.4.0-cu128-24.04,
# 2.6-r36.4.0-cu128-24.04. The r36.x Ubuntu 22.04 images (dustynv/l4t-pytorch:r36.*, python 3.10) are too old.
ARG BASE_IMAGE=dustynv/pytorch:2.7-r36.4.0-cu128-24.04
FROM ${BASE_IMAGE}

# Jetson wheels (torchvision etc. built against the image's torch). Override if the index moves.
ARG JETSON_PIP_INDEX=https://pypi.jetson-ai-lab.io/jp6/cu128
# 1 = install MuJoCo (4.1.0 = the tested version; --web needs mujoco.studio) for the simulation service; --real never imports it
ARG INSTALL_MUJOCO=1

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    AIR_PNP_PY=python3 \
    TORCH_HOME=/app/checkpoints/torch_home \
    HF_HOME=/cache/huggingface \
    HF_LEROBOT_HOME=/cache/huggingface/lerobot \
    MUJOCO_GL=egl

RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates libegl1 libgl1 libglib2.0-0 libgomp1 ffmpeg v4l-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# The base image points pip at https://pypi.jetson-ai-lab.dev (moved to .io): use PyPI + the Jetson index explicitly.
ENV PIP_INDEX_URL=https://pypi.org/simple
# torchvision built for the image's torch, from the Jetson index only (a PyPI aarch64 wheel targets stock torch)
RUN python3 -c "import torchvision" 2>/dev/null \
    || pip install --index-url "${JETSON_PIP_INDEX}" "torchvision==$(python3 -c 'import torch; v=torch.__version__.split("+")[0]; mj,mn=v.split(".")[:2]; print(f"0.{int(mn)+15}.*")')"

# Keep the base image's CUDA torch: every later pip install is constrained to exactly this version
# (and to its torchvision when the base has one), so nothing can replace it with a CPU wheel from PyPI.
RUN python3 - <<'PY'
import importlib, pathlib
lines = []
for m in ("torch", "torchvision"):
    try:
        lines.append(f"{m}=={importlib.import_module(m).__version__}")
    except ImportError:
        pass
pathlib.Path("/etc/air-pnp-constraints.txt").write_text("\n".join(lines) + "\n")
print(lines)
PY
ENV PIP_CONSTRAINT=/etc/air-pnp-constraints.txt

# LeRobot from the official repository at a pinned commit (= the version the policies were trained / tested with;
# third_party/ is not in the git repository), with the Dynamixel SDK
ARG LEROBOT_REPO=https://github.com/huggingface/lerobot.git
ARG LEROBOT_COMMIT=1396b9fab7aecddd10006c33c47a487ffdcb54b4
RUN git init -q /opt/lerobot && cd /opt/lerobot \
    && git remote add origin "${LEROBOT_REPO}" \
    && git fetch -q --depth 1 origin "${LEROBOT_COMMIT}" \
    && git checkout -q FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${LEROBOT_COMMIT}" \
    && rm -rf .git
RUN pip install --extra-index-url "${JETSON_PIP_INDEX}" "/opt/lerobot[dynamixel]" \
        "huggingface_hub[cli]" pyyaml opencv-python-headless imageio imageio-ffmpeg pillow \
    && if [ "${INSTALL_MUJOCO}" = "1" ]; then pip install "mujoco==4.1.0"; fi \
    && python3 -c "import torch, torchvision, lerobot; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'cuda build', torch.version.cuda)" \
    && grep -q "^torch==$(python3 -c 'import torch; print(torch.__version__)')$" /etc/air-pnp-constraints.txt

# runtime code only (Dockerfile.dockerignore keeps data/, outputs/, private/, checkpoints/, server/, ... out)
COPY sim /app/sim
COPY main /app/main
COPY framework /app/framework
COPY perception /app/perception
COPY planning /app/planning
COPY configs /app/configs
COPY run_framework.sh launcher.sh tui.sh /app/
COPY deploy/jetson/entrypoint.sh /app/deploy/jetson/entrypoint.sh
RUN chmod +x /app/run_framework.sh /app/launcher.sh /app/tui.sh /app/deploy/jetson/entrypoint.sh \
    && python3 -c "import curses, locale; print('curses', curses.version)" \
    && test ! -e /app/private && test ! -e /app/data && test ! -e /app/checkpoints

# checkpoints/act and the HF cache live in volumes (docker-compose.yml); HF_TOKEN only at run time (.env)
ENTRYPOINT ["/app/deploy/jetson/entrypoint.sh"]
CMD ["--help"]
