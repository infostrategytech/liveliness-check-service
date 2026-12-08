"""Loads every installed model through the service container and reports load time."""
from time import perf_counter

from liveness_service.api.container import ServiceContainer
from liveness_service.config.settings import get_settings


def main() -> None:
    container = ServiceContainer(get_settings())
    for name in ("face_detector", "face_landmarker", "occlusion_classifier", "pad_model", "face_embedder"):
        start = perf_counter()
        try:
            model = getattr(container, name)
            print(f"{name:22} loaded in {(perf_counter() - start) * 1000:7.1f} ms  "
                  f"({getattr(model, 'model_version', '')})")
        except Exception as exc:
            print(f"{name:22} unavailable: {exc}")
    container.close()


if __name__ == "__main__":
    main()
