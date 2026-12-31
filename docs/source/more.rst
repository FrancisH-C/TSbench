More information
================

Permission
----------

Permission can help avoid unwanted alteration of data, but limits
considerably the number of available methods. It applies to the data and
metadata in memory as well as on disk. With an increasing level of
permission for the loader, the options are :

-  'read' : Write nothing on disk. In memory, add datatypes and IDs, but
   neither change nor remove data or metadata.
-  'write' : Also write on disk: data, metadata, a new path or a copy of
   the dataset.
-  'overwrite' (default) : Do every operation, such as changing or
   removing data and metadata, in memory or on disk.

Performance
-----------

It is recommended to add time series one ID at a time, by giving the ``ID`` to
the method ``add_data``.

Multiprocessing
~~~~~~~~~~~~~~~

``LoadersProcess`` applies a function to every ID of every split of a
``datatype``, in parallel. Each of its input loaders goes through its own share
of the splits, in its own worker:

.. code:: python

   import pandas as pd

   from TSbench.TSdata import LoadersProcess, LoaderTSdf

   path = "data/more/"
   loader = LoaderTSdf(path, "Stock", split_pattern=["date1", "date2"])
   for split in ["date1", "date2"]:
       loader.set_current_split(split)
       loader.add_data(pd.DataFrame({"price": [10.0, 11.0, 12.0]}), ID="ABC")
       loader.write()

   def double(df):
       return 2 * df

   process = LoadersProcess(
       data_path=path,
       datatype="Stock",
       n_input_loaders=2,
       output_loader=LoaderTSdf(
           path, "Doubled", split_pattern=["date1", "date2"]
       ),
       process_df=double,
   )
   process.run_process()

How the data is stored
----------------------

The data
~~~~~~~~

Data is indexed using ``(ID, timestamp, dim)``. A series with several
dimensions has one row per timestamp and dimension.

======= ===================== ======== ============== = ==============
ID: str timestamp: int or str dim: str feature 1: any … feature n: any
======= ===================== ======== ============== = ==============
======= ===================== ======== ============== = ==============

Metadata
~~~~~~~~

Metadata is indexed using ``datatype``. List elements in metadata are
unique and unordered.

============= ======================== ============== ===================
datatype: str split_pattern: list[str] IDs: list[str] features: list[str]
============= ======================== ============== ===================
============= ======================== ============== ===================

The splits
~~~~~~~~~~

The ``split_pattern`` of a ``datatype`` names its files. It is stored in the
metadata.

A loader can work on some of the splits only: give their names as
``subsplit_pattern``, or their positions as ``subsplit_pattern_index``.
