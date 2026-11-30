# Sketch Search web demo

Draw a sketch and view its five predicted categories and the five most similar
training sketches. The browser client uses the team's existing retrieval API.
It runs locally with Python's standard library and needs no frontend build step.

## Start the frontend

Run this command from the repository root:

```sh
python -m http.server 8787 --bind 127.0.0.1 --directory web_demo
```

Open [the local demo](http://127.0.0.1:8787). Preview mode shows illustrative
results for the example drawings. Freehand strokes are kept in the current
page until you clear or reload it. To analyze a drawing with a real model,
open **Backend settings**, enter the base URL of the running API, and choose
**Connect**. You can also set the URL when opening the page, for example
`http://127.0.0.1:8787/?api=http://127.0.0.1:8000`.

## Connect the retrieval backend

See the [retrieval backend setup and API documentation](https://github.com/imalovelesspender/vector-sketch-classification/blob/cf7d59a0a79a80dd1cfc6dcb92c1e7d4dc211dbc/docs/RETRIEVAL_BACKEND.md).
For a backend on a separate origin, allow the frontend origin
`http://127.0.0.1:8787` in its CORS settings. Run the demo over HTTP when
the API is HTTP, or use HTTPS for both.

The frontend sends raw pixel coordinates to `POST /query`. One nested array
represents one pen stroke. It asks for five categories and five neighbors, and
draws the neighbor polylines returned by the API. The backend handles the model's
preprocessing, ranking, and scores.

```json
{
  "format": "points",
  "strokes": [[[12, 20], [54, 46]], [[25, 12], [25, 90]]],
  "k": 5,
  "top_n": 5,
  "include_strokes": true
}
```

For the selected Geometry5 model, the API deployment needs the Geometry5
checkpoint, matching preprocessing and an embedding database made with that
checkpoint. The same frontend works with the existing Point3 backend for
integration checks.
