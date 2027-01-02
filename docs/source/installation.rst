Installation
============

Install TSbench into a virtual environment, then add any optional dependency
groups you need. The optional R model support has its own setup further down.

Virtual environment setup
-------------------------

Install TSbench into a virtual environment so its dependencies stay isolated
from the system Python.

**Linux**

.. code-block:: shell

   python -m venv .venv
   source .venv/bin/activate

**Windows (conda)**

.. code-block:: shell

   conda create -n TSbench python=3.10
   conda activate TSbench

Then install TSbench from PyPI:

.. code-block:: shell

   python -m pip install TSbench

To work on TSbench itself, install it from a clone of the repository, in
editable mode, with the dependencies of the tests:

.. code-block:: shell

   git clone https://github.com/FrancisH-C/TSbench
   cd TSbench
   python -m pip install -e .[test]

To expose the environment as a Jupyter kernel:

.. code-block:: shell

   python -m pip install ipykernel ipython
   python -m ipykernel install --name TSbench --user

``TSbench.output.visualize.visualize_loader`` also needs ``ipywidgets``, from the
``notebook`` extra:

.. code-block:: shell

   python -m pip install "TSbench[notebook]"

``ArchModel``, the volatility models of the package
`arch <https://arch.readthedocs.io/>`_, needs the ``arch`` extra:

.. code-block:: shell

   python -m pip install "TSbench[arch]"

``SktimeModel``, which forecasts with any forecaster of the package
`sktime <https://www.sktime.net/>`_, needs the ``sktime`` extra:

.. code-block:: shell

   python -m pip install "TSbench[sktime]"

``DartsModel``, which forecasts with any model of the package
`Darts <https://unit8co.github.io/darts/>`_, needs the ``darts`` extra. It
installs the core of Darts, without PyTorch: its neural networks, such as
N-BEATS, also need ``pip install "darts[torch]"``. So does Darts itself once
PyTorch is installed, for instance by the ``chronos`` extra: it then imports
its neural networks, which need PyTorch Lightning.

.. code-block:: shell

   python -m pip install "TSbench[darts]"

``StatsForecastModel``, which forecasts with any model of the package
`statsforecast <https://nixtlaverse.nixtla.io/statsforecast/>`_, needs the
``statsforecast`` extra:

.. code-block:: shell

   python -m pip install "TSbench[statsforecast]"

``ChronosModel``, which forecasts with the pretrained models of
`Chronos <https://github.com/amazon-science/chronos-forecasting>`_, needs the
``chronos`` extra, which installs PyTorch. On a machine without a GPU, the
version of PyTorch for CPU is much smaller: install it first, from the index of
PyTorch.

.. code-block:: shell

   python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   python -m pip install "TSbench[chronos]"

The model downloads its weights from the Hugging Face Hub on first use, from
tens of megabytes for ``amazon/chronos-3-tiny``, the default, to gigabytes for
the largest models.

With ``DartsModel`` as well, install Darts with its ``torch`` extra (see
above):

.. code-block:: shell

   python -m pip install "TSbench[darts,chronos]" "darts[torch]"

``TimesFMModel``, which forecasts with the pretrained model
`TimesFM 2.5 <https://github.com/google-research/timesfm>`_, needs the
``timesfm`` extra, which also installs PyTorch, best in its version for CPU
on a machine without a GPU:

.. code-block:: shell

   python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   python -m pip install "TSbench[timesfm]"

The model downloads its weights, 925 MB under the Apache 2.0 license, from the
Hugging Face Hub on first use. The weights of TimesFM 3.0 have a
non-commercial license, and its code is not on PyPI: TimesFMModel does not
load it.

R support (rGARCH)
------------------

TSbench can run R models: ``rGARCH`` trains and forecasts GARCH models with
R's ``rugarch``. R support is **optional**. ``rGARCH`` runs R in one of two
ways, chosen with its ``backend`` argument:

* ``"rpy2"`` runs R inside the Python process through
  `rpy2 <https://rpy2.github.io/>`_: R starts once, and every call is fast.
  ``rpy2`` does not support Windows. This is the default when ``rpy2`` is
  installed, except on Windows.
* ``"Rscript"`` runs every call in a new ``Rscript`` process: it needs only R,
  so it also works on Windows, but every call starts R and loads ``rugarch``
  again, which takes about a second.

The rest of this page is a complete, step-by-step guide for **Ubuntu**. Notes
for Windows, Arch Linux and other distributions follow at the end.

What you need
~~~~~~~~~~~~~

R support has three layers, installed in this order:

1. **A recent R interpreter.** The current ``rpy2`` requires **R ≥ 4.5.0**.
   Ubuntu's default repositories ship an older R, so you must install R from
   the CRAN apt repository (below).
2. **The CRAN R packages**: ``rGARCH`` uses ``rugarch``, and ``jsonlite`` to
   exchange data with ``Rscript``.
3. **The Python bridge**, ``rpy2``, installed via the ``[R]`` extra of TSbench.
   It is optional: without it, ``rGARCH`` runs R with ``Rscript``.

.. note::

   Activate your virtual environment before installing the Python pieces, so
   ``rpy2`` lands in the project environment rather than the system Python.
   See `Virtual environment setup`_ above.

Ubuntu
~~~~~~

Step 1 -- Install a recent R from CRAN
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Add the CRAN apt repository, which provides the latest R 4.x. These are the canonical CRAN
steps (see the upstream `CRAN apt instructions
<https://cloud.r-project.org/bin/linux/ubuntu/>`_ for the authoritative,
release-specific version):

.. code-block:: shell

   # Helper packages used to add the repository
   sudo apt update -qq
   sudo apt install --no-install-recommends software-properties-common dirmngr

   # Add the CRAN signing key
   wget -qO- https://cloud.r-project.org/bin/linux/ubuntu/marutter_pubkey.asc \
     | sudo tee /etc/apt/trusted.gpg.d/cran_ubuntu_key.asc > /dev/null

Next, register the CRAN repository. Its URL ends with your Ubuntu release
**codename** followed by ``-cran40`` -- for example ``noble-cran40`` on 24.04 or
``jammy-cran40`` on 22.04. Rather than hard-coding the codename, detect it
automatically so the same commands work on any release.

Read the codename from ``/etc/os-release``, which is always present and needs no
extra package. ``$(. /etc/os-release && echo $VERSION_CODENAME)`` sources the
file in the substitution subshell and echoes its ``VERSION_CODENAME``
(e.g. ``noble``):

.. code-block:: shell

   echo "deb [signed-by=/etc/apt/trusted.gpg.d/cran_ubuntu_key.asc] https://cloud.r-project.org/bin/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME)-cran40/" \
     | sudo tee /etc/apt/sources.list.d/r-project.list > /dev/null

Verify you got R ≥ 4.5.0:

.. code-block:: shell

   R --version

Step 2 -- Install system build dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Both ``rpy2`` and several CRAN packages compile from source, so you need a C /
Fortran toolchain, the Python headers, and a few numeric libraries:

.. code-block:: shell

   sudo apt install -y \
     build-essential gfortran python3-dev \
     r-base-dev libgmp-dev libnlopt-dev

* ``build-essential`` / ``gfortran`` -- C and Fortran compilers used to build R
  packages and the ``rpy2`` C extension.
* ``python3-dev`` -- Python headers required to build ``rpy2``.
* ``r-base-dev`` -- R headers and the ``R CMD`` toolchain.
* ``libgmp-dev`` / ``libnlopt-dev`` -- numeric libraries used by the
  dependencies of ``rugarch``.

Step 3 -- Install the CRAN R packages
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: shell

   R -e 'install.packages(c("jsonlite","rugarch"), repos="https://cloud.r-project.org")'

This compiles the packages into your user R library and can take several
minutes. It must finish without error before continuing.

R library location
^^^^^^^^^^^^^^^^^^

Run ``R`` as your normal user, not with ``sudo``. As your user, R installs and
loads packages from a per-user library (the first entry of ``.libPaths()``).
This is the recommended setup and what Step 3 uses. Because ``rpy2`` starts R as the user running your Python process, keeping everything in this user library is what lets
``rpy2`` find the packages you installed. Check where R looks with:

.. code-block:: shell

   R -e '.libPaths()'

To make the user library explicit and stable across sessions: 

.. code-block:: shell

   R_LIBS_USER="$HOME/R/library"
   mkdir -p "$R_LIBS_USER"
   echo "R_LIBS_USER=$R_LIBS_USER" >> ~/.Renviron


Step 4 -- Install TSbench with R support
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With your virtual environment active:

.. code-block:: shell

   python -m pip install "TSbench[R]"   # or  "TSbench[all]"  for everything
   python -m pip install -e .[R]        # editable install, from a clone

Verifying the installation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Confirm the Python bridge can reach R and the wrapper imports:

.. code-block:: shell

   python -c "import rpy2.situation; rpy2.situation.report()"

It prints where ``rpy2`` found R (its ``R_HOME``, R version, and linked
libraries). Then train ``rGARCH`` on a simulated GARCH series, with each
backend:

.. code-block:: python

   from TSbench.TSmodels import GARCH, rGARCH

   garch = GARCH(A=[0.1], B=[0.8], C=0.2, drift=0.5)
   garch.generate(1000)
   for backend in ("rpy2", "Rscript"):
       model = rGARCH(backend=backend)
       model.set_data(garch.get_data())
       print(backend, model.train().coef)

Finally, run the R-marked tests (skipped by default):

.. code-block:: shell

   python -m pytest --run-R

Troubleshooting
~~~~~~~~~~~~~~~

**``package 'X' was found, but >= Y is required``**
    Your existing CRAN packages are stale. Refresh your user library, then
    reinstall:

    .. code-block:: shell

       R -e 'update.packages(ask=FALSE, repos="https://cloud.r-project.org", lib.loc=.libPaths()[1])'

**``rpy2`` build fails / cannot find R headers**
    Make sure ``r-base-dev`` and ``python3-dev`` are installed (Step 2) and that
    ``R`` is on your ``PATH`` (``which R``). ``rpy2`` locates R by running
    ``R RHOME`` at build time.

**``R_HOME`` not found at runtime**
    If ``rpy2`` builds but fails to start R, set ``R_HOME`` explicitly:

    .. code-block:: shell

       export R_HOME="$(R RHOME)"

**``libR.so: cannot open shared object file``**
    R was built without a shared library, or the loader cannot find it. Reinstall
    ``r-base`` from the CRAN repo (Step 1), or add R's library directory to the
    loader path:

    .. code-block:: shell

       export LD_LIBRARY_PATH="$(R RHOME)/lib:$LD_LIBRARY_PATH"

**``rugarch`` fails to load with ``undefined symbol: VECTOR_PTR``**
    A ``pytest`` run aborts while loading the R namespace:

    .. code-block:: text

       rpy2.rinterface_lib.embedded.RRuntimeError: Error: package or namespace
       load failed for 'rugarch' ... undefined symbol: VECTOR_PTR

    Your ``Rcpp`` / ``rugarch`` binaries were compiled under an older R (e.g.
    4.3.3). R 4.5.0 removed the internal ``VECTOR_PTR`` macro, so the old
    binaries are incompatible. ``apt`` has no prebuilt packages for R 4.5+
    (hence ``Unable to locate package r-cran-rugarch``) -- R must recompile them
    from source. Start R as your normal user (see `R library location`_), force a
    rebuild against the new engine, then quit:

    .. code-block:: r

       update.packages(checkBuilt = TRUE, ask = FALSE)
       install.packages(c("Rcpp", "rugarch"))   # if the error persists
       quit(save = "no")

    If R prompts for a CRAN mirror, choose ``1`` (the global cloud mirror).
    Afterwards the ``pytest`` run completes without the dynamic-linking error.

Removing R support
~~~~~~~~~~~~~~~~~~

R support is fully optional. To remove just the Python bridge:

.. code-block:: shell

   python -m pip uninstall rpy2

The core Python models continue to work; ``rGARCH`` then runs R with
``Rscript``, if R is installed.

Windows
~~~~~~~

``rpy2`` does not support Windows, so ``rGARCH`` runs R with ``Rscript``
there, and the ``[R]`` extra installs nothing on Windows.

1. Install R (≥ 4.5.0) with the installer from `CRAN
   <https://cloud.r-project.org/bin/windows/base/>`_.
2. Let TSbench find ``Rscript.exe``: add R's ``bin`` directory (such as
   ``C:\Program Files\R\R-4.6.0\bin``) to the ``PATH``, or set ``R_HOME`` to
   R's directory (such as ``C:\Program Files\R\R-4.6.0``).
3. Install the CRAN packages, which CRAN provides prebuilt for Windows:

   .. code-block:: shell

      Rscript -e "install.packages(c('jsonlite','rugarch'), repos='https://cloud.r-project.org')"

4. Install TSbench from a clone of the repository, with the dependencies of
   the tests, then run the R-marked tests:

   .. code-block:: shell

      python -m pip install -e .[test]
      python -m pytest --run-R

   The tests of the ``rpy2`` backend are skipped.

Other distributions
~~~~~~~~~~~~~~~~~~~

**Arch Linux.** Install the build toolchain, then pull the packages from the
AUR (``r-rugarch``, ``r-jsonlite``) or use the manual route below:

.. code-block:: shell

   sudo pacman -S gcc-fortran tcl tk
   R -e 'install.packages(c("jsonlite","rugarch"), repos="https://cloud.r-project.org")'
   python -m pip install "TSbench[R]"

**Any distribution (manual).** Install a recent R (≥ 4.5.0) through your
package manager, then:

.. code-block:: shell

   R -e 'install.packages(c("jsonlite","rugarch"), repos="https://cloud.r-project.org")'
   python -m pip install "TSbench[R]"
