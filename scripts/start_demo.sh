#!/usr/bin/env bash
# Start the retrieval backend (port 8000) and Anson's web demo (port 8787) for a screen recording.
#
#   scripts/start_demo.sh final      # Sihui's final Transformer, full 1.725M train index (default)
#   scripts/start_demo.sh final-demo # final model, 100-per-class index (34,500 sketches)
#   scripts/start_demo.sh geometry5  # Anson's Geometry5 fallback, 100-per-class index
#
# Then open http://127.0.0.1:8787/?api=http://127.0.0.1:8000   (Ctrl-C stops both servers)
# Paths are the local, gitignored artifacts described in docs/FINAL_MODEL_RETRIEVAL.md.
set -euo pipefail
cd "$(dirname "$0")/.."
R=results/retrieval
case "${1:-final}" in
  final)      CFG=configs/retrieval_backend.final.example.json; CKPT=$R/checkpoints/final_L8_D256/epoch11.pt
              DB=$R/db_final_L8_D256; CACHE=$R/cache/experiment_345_seed42 ;;
  final-demo) CFG=configs/retrieval_backend.final.example.json; CKPT=$R/checkpoints/final_L8_D256/epoch11.pt
              DB=$R/demo_db_final_pc100; CACHE=$R/cache/experiment_345_seed42 ;;
  geometry5)  CFG=configs/retrieval_backend.geometry5.example.json; CKPT=$R/checkpoints/G5_L6_H4_D128/best.pt
              DB=$R/demo_db_G5_pc100; CACHE=$R/cache/experiment_345_seed42_geometry5 ;;
  *) echo "usage: $0 [final|final-demo|geometry5]"; exit 2 ;;
esac
for p in "$CKPT" "$DB/meta.json" "$CACHE"; do [ -e "$p" ] || { echo "missing: $p"; exit 1; }; done
WEB=${WEB_DEMO_DIR:-../web_demo_anson/web_demo}
if [ ! -f "$WEB/index.html" ]; then   # Anson's web_demo from origin/anson/sketch-web-demo, unchanged
  git fetch -q origin anson/sketch-web-demo
  mkdir -p ../web_demo_anson && git archive origin/anson/sketch-web-demo web_demo | tar -x -C ../web_demo_anson
fi
RETRIEVAL_CONFIG=$CFG RETRIEVAL_CHECKPOINT=$CKPT RETRIEVAL_DATABASE=$DB RETRIEVAL_CACHE_ROOT=$CACHE \
  uvicorn src.api.app:create_app --factory --host 127.0.0.1 --port 8000 --log-level warning &
API=$!
python -m http.server 8787 --bind 127.0.0.1 --directory "$WEB" >/dev/null 2>&1 &
WEBPID=$!
trap 'kill $API $WEBPID 2>/dev/null' EXIT INT TERM
until curl -sf http://127.0.0.1:8000/health >/dev/null; do sleep 1; done
curl -s http://127.0.0.1:8000/health; echo
# warm-up: the first query after start-up or a long idle takes ~1 s (GPU kernels, index paging)
for i in 1 2 3; do curl -s -o /dev/null -X POST http://127.0.0.1:8000/query -H 'content-type: application/json' \
  -d '{"format":"points","strokes":[[[0,0],[60,0],[60,60],[0,60],[0,0]]],"k":5,"top_n":5,"include_strokes":true}'; done
echo "Open: http://127.0.0.1:8787/?api=http://127.0.0.1:8000"
wait $API
