"""
Flask application of the P07 prediction service: a thin HTTP layer over
StreamService (stream.py).

Endpoints:
    GET  /health            the service is up and the models are loaded
    GET  /models            models, prediction names, variables expected, temporal regime
    POST /predict           raw rows as CSV text: "time,value1,...,valueN" (one or more lines);
                            answers with the windows completed by them and, for each, the
                            prediction of every model (name, score, alarm).
                            ?detail=1 adds the event ids of each observation window.
    POST /reset             forget the stream (before a new replay)

Example (from the computer, with `make serve7` running):
    curl -s -X POST -H "Content-Type: text/csv" --data-binary @rows.csv http://localhost:8000/predict
"""
import logging

from flask import Flask, jsonify, request

from mlops4ofp.serving.stream import StreamService


def create_app(service: StreamService) -> Flask:
    app = Flask("mlops4ofp-service")
    logging.getLogger("werkzeug").setLevel(logging.ERROR)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "models": len(service.models)})

    @app.get("/models")
    def models():
        return jsonify(service.describe())

    @app.post("/predict")
    def predict():
        try:
            result = service.process_csv(request.get_data(as_text=True), detail=request.args.get("detail") == "1")
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        return jsonify(result)

    @app.post("/reset")
    def reset():
        service.reset()
        return jsonify({"status": "reset"})

    return app


def main(argv=None):
    """python -m mlops4ofp.serving.app --package <dir> [--host 0.0.0.0] [--port 8000]"""
    import argparse

    from werkzeug.serving import run_simple

    parser = argparse.ArgumentParser(description="MLOps4OFP prediction service")
    parser.add_argument("--package", required=True, help="P06 package folder")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    service = StreamService(args.package)
    print(f"[OK] {len(service.models)} model(s) loaded: "
          + ", ".join(f"{m['model_id']} ({m['prediction_name']})" for m in service.models))
    print(f"[OK] Service at http://localhost:{args.port}  (GET /health, GET /models, POST /predict, POST /reset)")
    print("     Stop it with Ctrl-C.")
    run_simple(args.host, args.port, create_app(service), threaded=False)


if __name__ == "__main__":
    main()
