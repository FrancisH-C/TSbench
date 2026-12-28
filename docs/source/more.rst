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

It is recommended to add timeseries with the method ``add_ID``.

Multiprocessing
~~~~~~~~~~~~~~~

Multiprocessing is possible. Parallel attribute must be set to ``True``
if the loader is intended to be used in parallel. The metadata output
will therefore be base on loader datatype and split. To generate the
``metadata.pqt``, the method ``merge_metadata`` must be used after all
the parallel processes are completed.

How the data is stored
----------------------

The data
~~~~~~~~

Data is indexed using ``(ID, timestamp)``.

======= ============== ============== = ==============
ID: str timestamp: str feature 1: any … feature n: any
======= ============== ============== = ==============
======= ============== ============== = ==============

Metadata
~~~~~~~~

Metadata is indexed using ``datatype``. List elements in metadata are
unique and unordered.

============= ================ ============== ===================
datatype: str split: list[str] IDs: list[str] features: list[str]
============= ================ ============== ===================
============= ================ ============== ===================

The splits
~~~~~~~~~~

First, the ``split`` is defined and store in metadata. The data is
written on disk accordingly.

Then, ``split_names`` is an array of names to tell which names to work
with from the original ``split``. ``split_indices`` can be used instead.
