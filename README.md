# RoboCom

Working repository for RoboCom.

## Prerequisites

Isaacsim6.0 with it's conda environment.

Qwen-72B-Instruct (through HuggingFace API key or local installation).

The data is not included due to space constraints. The data can be downloaded from SAGE published dataset and put in data folder of the directory.

## Running it

```bash
cd robocom/kits/sage_ui
./run_bridge.sh
```

Then open <http://127.0.0.1:8777/> in a browser.

The launcher picks the first three layouts in `kits/data/` and prints which it
chose. To name them:

```bash
./run_bridge.sh ../data/20251213_051113_layout_05646dc7/layout_05646dc7.json \
                ../data/20251218_094149_layout_5506fdf7/layout_5506fdf7.json
```

Stop with Ctrl-C.
