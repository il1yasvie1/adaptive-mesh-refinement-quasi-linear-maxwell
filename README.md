# adaptive-mesh-refinement-quasi-linear-maxwell

This repository contains the source code for the numerical experiments presented in the paper "Adaptive edge element methods for quasilinear Maxwell problems with strong convergence for Gauss’s law".

## Prerequisites

The implementation is based on the **FEniCSx**.

* **[FEniCSx](https://fenicsproject.org/download/)**: Version `0.11.0.dev0`. You may pull the environment via Docker: 
  `docker run -it dolfinx/dolfinx:nightly`
* **[ngsPETSc](https://ngspetsc.readthedocs.io/en/latest/install.html)**: Build from source using the [specific branch](https://github.com/il1yasvie1/ngsPETSc)
* **Python Libraries**: `pip install pandas`

## Usage

You can run the experiments using the `solve.py` script with the following arguments:
```bash
python solve.py --eg <EXAMPLE> --deg <DEGREE> --<uniform | adaptive | gamma <LEVEL>>
```
