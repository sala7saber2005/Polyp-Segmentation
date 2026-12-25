# IEEE Technical Report Source

The two-column IEEE-format technical report (`report/Polyp_Segmentation_IEEE_Report.pdf`) is generated programmatically with ReportLab:

```bash
pip install reportlab pillow matplotlib
python report/source/diagram.py report/source/pipelines_diagram.png
python report/source/build_report.py . report/Polyp_Segmentation_IEEE_Report.pdf report/source/pipelines_diagram.png 2=wide_diagram 3=wide_verify 4=wide_freq 6=wide_resto 7=wide_results 9=wide_fail
```

Run from the root of `Polyp-Segmentation`. Figures are loaded directly from `experiments/` and `report/source/pipelines_diagram.png`.
