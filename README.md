# TransformerToBiology

Analysis and figure-generation code for the TransformerToBiology project. The
primary entry point is `src/main.py`, which is organized into Spyder/IPython
cells for interactive analysis and plotting.

## Environment

`environment.yml` specifies the project's non-PyTorch Python dependencies.
PyTorch and TorchVision must be installed separately so that their CUDA build
can match the target machine. An NVIDIA GPU is strongly recommended for raw
model analysis.

Create the environment from the repository root:

```powershell
conda env create -f environment.yml
conda activate t2b
```

Install PyTorch and TorchVision after activating the environment. Use the
command shown by the [PyTorch installation selector](https://pytorch.org/get-started/locally/)

Running with a GPU is strongly recommended. CPU execution is supported but can be substantially slower.  Set `DEFAULT_DEVICE = 'cpu'` in `src/main.py` when running without a GPU. 

## Required Data Layout

`src/main.py` resolves all paths relative to the repository root. The `data/`
directory must be located at the repository root, alongside `src/` (not inside
`src/`). To run raw analyses, unzip data and checkpoints under `data/` using
this layout:

```text
data/
  detron_models/
  detron_eyedata/
  detron_gamedata/
  detron_joystickdata/
  omega_models/
  omega_eyedata/
  omega_gamedata/
  omega_joystickdata/
  eyedata_for_human_experiment/  
  human_data/
  intermediate_data/             # generated/reusable analysis cache
```

The model checkpoint filenames expected for each subject are declared in
`MODEL_FILES` near the top of `src/main.py`. Keep `pacmanicons/` at the
repository root when using figures that render game elements.

## Running Analyses

The script is designed for Spyder. Configure Spyder to use the `t2b`
interpreter, open `src/main.py`, and run its cells in order.

1. Run the initial settings cell and choose a subject/device. In an interactive
   console, use `make_config` to switch subject safely:

   ```python
   CONFIG = make_config('detron', device='cuda')
   # or
   CONFIG = make_config('omega', device='cuda')
   ```

2. Choose the cache mode when calling an analysis function:

   - `mode='auto'`: load a cache when present; otherwise compute and save it.
   - `mode='cache'`: load only; raise an error when the cache is absent.
   - `mode='recompute'`: recompute and overwrite the cache.

3. To run or load the reusable analysis batch, execute the analysis cell or
   call:

   ```python
   analysis_outputs = run_all_reusable_analysis(CONFIG, mode='auto')
   ```

   The current pipeline uses the `feature_specific_weight` shared-map solver.
   Its intermediate results, along with the reusable base analyses, are stored
   in `data/intermediate_data/`.

4. To run one analysis interactively, call its stage directly. For example:

   ```python
   latentmaps = analyze_latentmaps(CONFIG, mode='auto')
   l2_corr = analyze_l2_reconpearsoncorr(CONFIG, mode='auto')
   ```

## Generating Figures

Create a plotting context after the relevant caches exist:

```python
plot_ctx = make_plot_context(CONFIG)
plot_cell09_modelperformance(plot_ctx)
```

Each plot module cell at the end of `src/main.py` calls one plotting wrapper.
Run an individual cell in Spyder to generate only that figure. Set
`RUN_PLOT_CELLS = False` before executing the whole file when figures should
not be generated automatically. Figure files and JSON statistical summaries are
written to `results/`.

Running the script directly executes all top-level cells in order:

```powershell
python src/main.py
```

## Reproducibility Notes
- Existing caches can be reused through `mode='auto'` or `mode='cache'`; raw
  analysis is required only when a requested cache is absent or when
  `mode='recompute'` is selected.
