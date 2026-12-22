#!/usr/bin/env bash
# Fetch the public inputs of the MFEval demo into <data> (about 640 MB, no account):
#   <data>/results/*.json   the four example result files in the authors' Google
#                           Drive folder linked in the README (599 MB)
#   <data>/nuscenes/        nuScenes v1.0-mini metadata tables and the 4 map masks
#                           that NuScenes() loads (about 40 MB). The public
#                           v1.0-mini.tgz (4.2 GB) is streamed only until these 17
#                           files are out; no images, lidar or radar are written.
#                           Use of nuScenes is subject to its terms.
# Usage: docker/fetch_data.sh <data>
set -euo pipefail
DATA=${1:?usage: $0 <data>}
mkdir -p "$DATA/results" "$DATA/nuscenes"

while read -r name id sha; do
  out="$DATA/results/$name"
  if ! echo "$sha  $out" | sha256sum -c --status 2>/dev/null; then
    curl -fL -o "$out" \
      "https://drive.usercontent.google.com/download?id=$id&export=download&confirm=t"
    echo "$sha  $out" | sha256sum -c
  fi
done <<'LIST'
lapred_gt.json 1rptjwhpVbJLUAIgSwN7MU2_Sp0KzQI5_ a03fdeab853ef4e4c8b419494a69c307c59459ee3059686d7f420f0f6639e6d5
lapred_uniad.json 1EpjO0rUF7dxO6koyanmWjAYDrfFpEdij 0dab6f0899c8878894466f91d314fe1f45ececef095abb53657a4721998bd4b9
lapred_ViP3D.json 1jYGYnolE8lIg08bZ5D8YYjOdRYUe679x 5a2da33fcffb99fc1a1c7372890f1ae6a34617d64f3e2c5f820f74901f1fe1b7
ViP3D.json 14v3xmTThWn3Pqyd6nFfSAxbqDgTUEZ6x c10548679faf5e6f41927cfaf10b8bfeeb03c34324a0aeb66ed6331acce65c4c
LIST

TABLES="attribute calibrated_sensor category ego_pose instance log map sample
        sample_annotation sample_data scene sensor visibility"
MAPS="93406b464a165eaba6d9de76ca09f5da 53992ee3023e5494b90c316c183be829
      37819e65e09e5547b8a3ceaefba56bb2 36092f0b03a857c6a3403e25b4b7aab3"
if [ ! -f "$DATA/nuscenes/v1.0-mini/visibility.json" ]; then
  MEMBERS=()
  for m in $MAPS; do MEMBERS+=("maps/$m.png"); done
  for t in $TABLES; do MEMBERS+=("v1.0-mini/$t.json"); done
  # tar stops once all members are out; curl then reports a broken pipe (expected).
  curl -sSL https://www.nuscenes.org/data/v1.0-mini.tgz \
    | tar -xz -C "$DATA/nuscenes" --occurrence=1 "${MEMBERS[@]}" || true
fi
for t in $TABLES; do
  python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$DATA/nuscenes/v1.0-mini/$t.json"
done
for m in $MAPS; do test -s "$DATA/nuscenes/maps/$m.png"; done
echo "Data ready in $DATA"
