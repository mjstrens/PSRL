Use the conda env baseVS12 (has gradio, numba, numpy, matplotlib, Pillow):
`C:\Users\mjstr\Anaconda3\envs\baseVS12\python.exe`

Run tests from the repo root with `PYTHONPATH=.`:

```powershell
$env:PYTHONPATH='.'; & C:\Users\mjstr\Anaconda3\envs\baseVS12\python.exe -m unittest tests.test_state_vectors tests.test_visualization
```

The app serves on http://127.0.0.1:8000. Stop any test-launched app process when done so the port is freed.
