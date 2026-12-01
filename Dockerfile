# ============================================================
# MLOps4OFP — SEDA: execution environment of the workflow
# ============================================================
# One image for macOS (Intel and Apple Silicon), Windows and Linux.
# It contains Python 3.11, the dependencies pinned in requirements.lock
# and the tools of the workflow (make, git, dvc, mlflow).
#
# Code and data are NOT in the image: the repository is mounted
# on /work (see compose.yaml), so the results stay in your folder.
# ============================================================
FROM python:3.11-slim-bookworm

ENV MLOPS4OFP_CONTAINER=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/mlops \
    MPLCONFIGDIR=/tmp/matplotlib \
    TF_CPP_MIN_LOG_LEVEL=2

# System tools
RUN apt-get update \
 && apt-get install -y --no-install-recommends make git \
 && rm -rf /var/lib/apt/lists/*

# Python dependencies (exact versions)
COPY requirements.lock /tmp/requirements.lock
RUN pip install -r /tmp/requirements.lock && rm /tmp/requirements.lock

# User: the container acts with the UID of the owner of the mounted folder,
# so that the files it creates are yours (see entrypoint).
RUN mkdir -p /home/mlops /work && chmod 1777 /home/mlops \
 && git config --system --add safe.directory '*' \
 && printf '%s\n' \
      'PS1="(mlops4ofp) \w \$ "' \
      'echo "MLOps4OFP — container ready. Type: make help-setup"' \
      >> /etc/bash.bashrc

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

WORKDIR /work
ENTRYPOINT ["entrypoint.sh"]
CMD ["bash"]
