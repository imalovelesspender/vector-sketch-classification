# Run the Geometry5 sketch retrieval backend

The service uses the selected six-layer Geometry5 checkpoint. It preserves the
existing `POST /query` contract so the web drawing board can send raw canvas strokes.
The classifier head supplies the displayed labels. Cosine search supplies similar
drawings from the training split.

Install `requirements-backend.txt` in an environment with PyTorch, then run from
the repository root in PowerShell:

```powershell
$env:RETRIEVAL_CHECKPOINT = "<path to the selected Geometry5 best.pt>"
$env:RETRIEVAL_CACHE_ROOT = "<path to geometry5_full_cache_20261118>"
$env:RETRIEVAL_DATABASE = "<new directory for the Geometry5 embedding database>"
$env:RETRIEVAL_CONFIG = "configs/retrieval_backend.geometry5.example.json"

python scripts/build_embedding_db.py --checkpoint $env:RETRIEVAL_CHECKPOINT --cache-root $env:RETRIEVAL_CACHE_ROOT --out $env:RETRIEVAL_DATABASE --device auto --batch-size 256
python -m uvicorn src.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

Build the index once per checkpoint, then reuse it when restarting the server.
Check `GET /health` for `geometry5_transformer` and the indexed sample count.
Set the browser frontend's backend URL to `http://127.0.0.1:8000`.

The existing data cache provides five features for indexing. Live inputs use
the existing canvas preprocessing followed by the same centered x/y calculation.
The API verifies the checkpoint hash and class order when loading the database.
Checkpoints, data and generated embeddings remain in local storage.
