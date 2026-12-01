# Microplastic Particle Analyzer

Streamlit app that outlines, classifies and measures particles in microscope images of filtered water with a
YOLO11n-seg model: microplastic fragments, fibers, films and pellets, mineral silt, and diatoms.

Results are detection results only, not a drinking-water safety rating.

## Run locally

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run streamlit_app.py
```

## Files

| File | Purpose |
| --- | --- |
| `streamlit_app.py` | The app |
| `particle_report.py` | Stat cards, composition pie, size histogram and tables |
| `sem_live_analyzer.py` | Runs the model and measures each particle |
| `models/particles_v1.pt` | Trained model, version 1 |
| `sem_images/` | Sample images |
| `requirements.txt`, `packages.txt` | Python and system packages for Streamlit Community Cloud |

## License and credits

AGPL-3.0, because the app uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).

Training data (CC-BY-4.0):
[Microplastic-Fragments-WWTP-Dataset](https://huggingface.co/datasets/andreusv/Microplastic-Fragments-WWTP-Dataset)
and [Images of diatoms for CNN model training](https://doi.org/10.5281/zenodo.21295927).
