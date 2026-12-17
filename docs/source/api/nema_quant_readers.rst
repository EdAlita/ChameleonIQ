nema_quant.readers
==================

Readers for NIfTI, DICOM, Analyze, ECAT7 and RAW images. See :doc:`../guides/input_formats`
for the behaviour of each format.

.. automodule:: nema_quant.readers
   :members:
   :exclude-members: ImageMetadata

Metadata
--------

.. autoclass:: nema_quant.readers.ImageMetadata
   :no-index:

Adding a format
---------------

A reader is a class with a ``name``, a tuple of ``extensions``, a ``can_read(path)``
content check and a ``read(path, **options)`` method that returns
``(float32 array in (z, y, x) order, ImageMetadata)``. Decorate it with
:func:`~nema_quant.readers.register_reader`:

.. code-block:: python

    from nema_quant.readers import register_reader
    from nema_quant.readers.base import make_metadata

    @register_reader
    class MyReader:
        name = "myformat"
        extensions = (".my",)

        def can_read(self, path):
            return path.read_bytes()[:4] == b"MYFM"

        def read(self, path, frame=None):
            image = ...  # float32, (z, y, x)
            return image, make_metadata(
                image, spacing=(1, 1, 1), origin=(0, 0, 0),
                direction=(1, 0, 0, 0, 1, 0, 0, 0, 1), format=self.name, source_path=path,
            )

Format modules
--------------

.. automodule:: nema_quant.readers.dicom
   :members:

.. automodule:: nema_quant.readers.ecat
   :members:

.. automodule:: nema_quant.readers.analyze
   :members:

.. automodule:: nema_quant.readers.raw
   :members:

.. automodule:: nema_quant.readers.cli_support
   :members:
