# Research phases

This folder groups the project's numbered research scripts, earlier dashboard versions, and standalone phase comparison files. The current dashboard remains at the repository root as `waterqualityai_final.py`.

## Running a phase

Run phase commands from the **repository root**, rather than changing into this folder. Data and model paths are relative to that working directory.

```bash
python -m pip install -r requirements-research.txt
python phases/phase46_2.py
```

That comparison script reads `outputs/phase46_1_validated_data.csv` and writes its standalone comparison table to this folder. Generated research datasets, imagery, and reports generally remain under `outputs/`; early stages also use the sample TIFF paths at the repository root.

For historical analysis and final reporting, follow the ordered commands in the [main README](../README.md#research-workflow). Satellite collection stages also require authorized Earth Engine credentials and a configured Cloud project.

## Earlier dashboards and pipeline runner

The numbered Streamlit applications are historical versions. Start one from the repository root with its full path, for example:

```bash
python -m streamlit run phases/phase51_4_final_waterqualityai.py
```

The separate `phase40_dynamic_pipeline.py` is the interactive pipeline runner previously stored as `outputs/phase40.py`. It selects a study area and runs Phases 34–38 from this folder. Launch it from the repository root:

```bash
python phases/phase40_dynamic_pipeline.py
```

This runner performs live satellite processing and regenerates its output files. The other `phase40.py` is preserved as the multi-location analysis stage.

For the current integrated dashboard, use:

```bash
python -m streamlit run waterqualityai_final.py
```
