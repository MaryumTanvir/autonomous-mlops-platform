from exporter.metrics import DATALAKE_UNAVAILABLE

print("Simulating datalake failure...")

DATALAKE_UNAVAILABLE.inc()

print("Datalake failure metric incremented.")