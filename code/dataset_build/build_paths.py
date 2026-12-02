"""Folders of the dataset build, set by the environment variables BUILD_ROOT, PASS1_ROOT, BUILD_INPUTS and SOURCE_MAPS (defaults in code/README.md)."""
import os

CODE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(CODE))
PIPELINE = f"{REPO}/code/pipeline"
BUILD_ROOT = os.environ.get("BUILD_ROOT", f"{REPO}/build_work").rstrip("/")
PASS1_ROOT = os.environ.get("PASS1_ROOT", f"{BUILD_ROOT}/pass1").rstrip("/")
INPUTS = os.environ.get("BUILD_INPUTS", f"{BUILD_ROOT}/inputs").rstrip("/")
SOURCE_MAPS = os.environ.get("SOURCE_MAPS", f"{REPO}/source_maps").rstrip("/")
WORK = f"{BUILD_ROOT}/work"                    # candidate search and cloud screening (t1_stac ... t3_ocm, u1_assets)
WORK_BUILD = f"{BUILD_ROOT}/work_build"        # nine-band asset list (u1_assets)
INTER_BUILD = f"{INPUTS}/intermediate_build"  # per-sheet scene table (scene_selection.csv) and side maps (sat_scl/, sat_ocm/) of stage 1
TEMPLATES = f"{INPUTS}/templates"              # column template of metadata/scene_selection.csv (scene_selection.csv)
INTER_GRID = f"{INPUTS}/intermediate_grid"     # intermediate tile grid (tiles.csv, labels_raw/) of the cloud-screening windows and substrate masks
