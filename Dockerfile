# MFEval (ICRA 2024): evaluation protocol for motion forecasting with real-world
# perception inputs. CPU only. Demo on the public nuScenes v1.0-mini metadata.
#
#   docker/fetch_data.sh <data>          # ~640 MB, no account needed
#   docker build -t osrr/valeoai__mfeval:demo .
#   docker run --rm -v <data>:/data:ro osrr/valeoai__mfeval:demo
#
# Full nuScenes val (needs your own nuScenes download, laid out as in the README;
# not tested by us; eval.py writes into <results>, which uid 1000 must be able to write):
#   docker run --rm -v <nuscenes>:/opt/mfeval/data/nuscenes:ro -v <results>:/results \
#     osrr/valeoai__mfeval:demo python eval.py --result_path=/results/<file>.json --modes=10
FROM python:3.9-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# The three pins of the README, resolved together.
RUN pip install --no-cache-dir numpy==1.23.5 scipy==1.10.0 nuscenes-devkit==1.1.10

ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

WORKDIR /opt/mfeval
COPY . .

RUN useradd --create-home --uid 1000 mfeval
USER mfeval

CMD ["python", "docker/run_demo.py"]
