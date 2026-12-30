"""Execute all experiments with the current Python as the notebook kernel."""

import sys
from pathlib import Path

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient


class LocalKernel(KernelSpecManager):
    def get_kernel_spec(self, kernel_name):
        spec = super().get_kernel_spec(kernel_name)
        spec.argv[0] = sys.executable
        return spec


path = Path(sys.argv[1] if len(sys.argv) > 1 else "investigation.ipynb")
notebook = nbformat.read(path, as_version=4)
client = NotebookClient(
    notebook, timeout=1800, kernel_name="python3", record_timing=False
)
client.km = client.create_kernel_manager()
client.km.kernel_spec_manager = LocalKernel()
client.owns_km = True
client.on_cell_start = lambda cell, cell_index: print(
    "Running cell", cell_index, flush=True
)
client.execute()
nbformat.write(notebook, path)
