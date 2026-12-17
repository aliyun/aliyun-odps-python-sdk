.. _api_maxstorage:

MaxStorage
==========

Client
------

.. autoclass:: odps.maxstorage.MaxStorageClient
    :members:
    :exclude-members: storage_rest, stub

Read Sessions
-------------

.. autoclass:: odps.maxstorage.TableReadSession
    :members:

.. autoclass:: odps.maxstorage.InstanceReadSession
    :members:

.. autoclass:: odps.maxstorage.IndexedInputSplit
    :members:

.. autoclass:: odps.maxstorage.RowRangeInputSplit
    :members:

Readers
-------

.. autoclass:: odps.maxstorage.ArrowReader
    :members:

.. autoclass:: odps.maxstorage.ArrowRecordReader
    :members:

Write Sessions
--------------

.. autoclass:: odps.maxstorage.TableWriteSession
    :members:

Session Descriptors
-------------------

.. autoclass:: odps.maxstorage.SessionDescriptor
    :members:

Writers
-------

.. autoclass:: odps.maxstorage.TableArrowWriter
    :members:

.. autoclass:: odps.maxstorage.TableArrowBlobUploadWriter
    :members:

.. autoclass:: odps.maxstorage.TableBlockWriter
    :members:

.. autoclass:: odps.maxstorage.AppendTableRecordWriter
    :members:

.. autoclass:: odps.maxstorage.DeltaTableRecordWriter
    :members:


Write Results
-------------

.. autoclass:: odps.maxstorage.BlockWriteResult
    :members:

Blob I/O
--------

.. autoclass:: odps.maxstorage.BlobManager
    :members:

.. autoclass:: odps.maxstorage.BlobRecord
    :members:

.. autoclass:: odps.maxstorage.BlobDataIterator
    :members:
    :exclude-members: read_data, skip_remaining_data_and_footer

.. autoclass:: odps.maxstorage.BlobStreamReader
    :members:

.. autoclass:: odps.maxstorage.BlobStreamWriter
    :members:

.. autoclass:: odps.maxstorage.BlobWriteItem
    :members:
    :exclude-members: write_frame_to, ChecksumType

Schema and Options
------------------

.. autoclass:: odps.maxstorage.WriteMode
    :members:

.. autoclass:: odps.maxstorage.SplitMode
    :members:

.. autoclass:: odps.maxstorage.SplitOptions
    :members:

.. autoclass:: odps.maxstorage.IncrementalReadOptions
    :members:

.. autoclass:: odps.maxstorage.BatchCompatibleOptions
    :members:

.. autoclass:: odps.maxstorage.DataFormat
    :members:

.. autoclass:: odps.maxstorage.SessionStatus
    :members:

.. autoclass:: odps.maxstorage.SessionKind
    :members:

.. autoclass:: odps.maxstorage.Status
    :members:

.. autoclass:: odps.maxstorage.TimestampUnit
    :members:

Errors
------

.. autoclass:: odps.maxstorage.MaxStorageError
    :members:

.. autoclass:: odps.maxstorage.StorageServiceError
    :members:

.. autoclass:: odps.maxstorage.StorageClientError
    :members:

.. autoclass:: odps.maxstorage.BlobDownloadError
    :members:
