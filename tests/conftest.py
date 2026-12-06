"""pytest entry point: mark the process as the test suite before any niftybot module is imported."""
import os

os.environ["NIFTYBOT_TEST_MODE"] = "1"
