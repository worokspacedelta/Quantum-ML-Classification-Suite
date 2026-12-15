# Environment setup

## Requirements

- Python 3.10 or newer (Python 3.11 is a practical choice).
- A working C/C++ build toolchain may be needed by some scientific packages
  on less common platforms.
- Internet access for the initial package installation.

## macOS / Linux

```bash
cd Quantum-ML-Classification-Suite
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Windows PowerShell

```powershell
cd Quantum-ML-Classification-Suite
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Verify installation

```bash
python -c "import qiskit, qiskit_aer, qiskit_machine_learning, sklearn; print('Qiskit', qiskit.__version__); print('Aer', qiskit_aer.__version__)"
pytest -q
```

If dependency resolution fails, do not randomly mix Qiskit versions. Create a
fresh virtual environment, upgrade pip, and install the requirements together.
Save the exact resolved versions using:

```bash
pip freeze > environment-lock.txt
```

The project uses Qiskit primitives and the Qiskit Machine Learning QSVC/VQC
interfaces. Minor upstream API changes can occur; consult the official
documentation links in `docs/REFERENCES.md` if an import or primitive
constructor differs in a newly released version.


## API compatibility note

The implementation follows the Qiskit Machine Learning 0.9-era V2 primitive
interfaces: `StatevectorSampler`, `ComputeUncompute`, `FidelityQuantumKernel`,
`QSVC`, and `VQC`. In this API family, `ComputeUncompute` is imported from
`qiskit_machine_learning.state_fidelities`. If you intentionally install an
older Qiskit Machine Learning release, use that release's matching tutorials
rather than mixing old and new primitive examples.
