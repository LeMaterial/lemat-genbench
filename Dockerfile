# syntax=docker/dockerfile:1
# The submission scoring dashboard. Credentials and state are mounted at run time, never built in.
#
#   docker build -t genbench-scoring \
#     --build-context ssync=$HOME/projects/ssync-workspace/ssync \
#     --build-arg COMMIT=$(git describe --always --dirty) .
#
#   docker run -d --name genbench-scoring -p 127.0.0.1:8791:8791 \
#     -v genbench-scoring:/srv/lemat-genbench/results/hf_scoring \
#     -v ~/.cache/huggingface/token:/home/app/.cache/huggingface/token:ro \
#     --env-file /path/to/scoring.env \
#     -v ~/.ssh:/home/app/.ssh:ro \
#     -v ~/.config/ssync:/home/app/.config/ssync:ro \
#     -v ~/.config/gcloud:/home/app/.config/gcloud \
#     genbench-scoring
#
# Keep it on 127.0.0.1 until the page has real login: its button opens pull requests with the mounted token.
FROM gcr.io/google.com/cloudsdktool/google-cloud-cli:560.0.0-slim

ARG APP_UID=1000
ARG COMMIT=unknown

COPY --from=ghcr.io/astral-sh/uv:0.11.16 /uv /usr/local/bin/uv
ENV UV_PYTHON=3.11 UV_PYTHON_INSTALL_DIR=/opt/uv-python

RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-client rsync \
    && rm -rf /var/lib/apt/lists/* \
    && userdel cloudsdk \
    && groupadd -f -g "$APP_UID" app \
    && useradd -u "$APP_UID" -g "$APP_UID" -m -d /home/app app \
    && install -d -o app -g app -m 700 /home/app/.ssh \
    && install -d -o app -g app /home/app/.config /home/app/.config/ssync /home/app/.cache /home/app/.cache/huggingface

# Named build context, so ssync's own config.yaml and jobs.db stay out of the image.
COPY --from=ssync pyproject.toml uv.lock README.md /opt/ssync/
COPY --from=ssync src /opt/ssync/src
RUN cd /opt/ssync \
    && uv sync --locked --no-dev --no-editable \
    && ln -s /opt/ssync/.venv/bin/ssync /usr/local/bin/ssync

# ssync copies to <work_dir>/<local folder name>: this name has to match the code on the cluster.
WORKDIR /srv/lemat-genbench
COPY --chown=app:app . .
RUN install -d -o app -g app results results/hf_scoring

USER app
RUN uv sync --script scripts/hf_scoring.py

ENV HF_SCORING_BIND=0.0.0.0 \
    HF_SCORING_COMMIT=$COMMIT \
    HF_HUB_CACHE=/srv/lemat-genbench/results/hf_scoring/hf-cache
EXPOSE 8791
CMD ["uv", "run", "--script", "scripts/hf_scoring.py", "serve"]
