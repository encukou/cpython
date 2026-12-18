.. highlight:: c

.. _iterator-objects:

Iterator Objects
----------------

Python provides two general-purpose iterator objects.  The first, a sequence
iterator, works with an arbitrary sequence supporting the :meth:`~object.__getitem__`
method.  The second works with a callable object and a sentinel value, calling
the callable for each item in the sequence, and ending the iteration when the
sentinel value is returned.


.. c:function:: PyObject* PySeqIter_New(PyObject *seq)

   Return an iterator that works with a general sequence object, *seq*.
   The iteration is done by indexing the sequence with integer arguments
   starting at 0.
   It ends when the sequence raises :exc:`IndexError` for the
   subscripting operation.

   This matches the one-argument form of the :func:`iter` built-in function,
   for sequence types that don't :meth:`~object.__iter__`\ -based iteration.

.. c:function:: int PySeqIter_Check(PyObject *op)

   Return true if the type of *op* is a general sequence iterator,
   as returned by :c:func:`PySeqIter_New`.
   This function always succeeds.


.. c:function:: PyObject* PyCallIter_New(PyObject *callable, PyObject *sentinel)

   Return a new callable-based iterator, like the two-argument form of
   the :func:`iter` built-in function.
   The first parameter, *callable*, can be any Python callable object that can
   be called with no parameters; each call to it should return the next
   item in the iteration.  When *callable* returns a value equal to
   *sentinel*, the iteration will be terminated.


.. c:function:: int PyCallIter_Check(PyObject *op)

   Return true if the type of *op* is a callable-based iterator, as returned
   by :c:func:`PyCallIter_New` or the :func:`iter` built-in function.
   This function always succeeds.


Range Objects
^^^^^^^^^^^^^

.. c:var:: PyTypeObject PyRange_Type

   The type object for :class:`range` objects.


.. c:function:: int PyRange_Check(PyObject *o)

   Return true if the object *o* is an instance of a :class:`range` object.
   This function always succeeds.


Builtin Iterator Types
^^^^^^^^^^^^^^^^^^^^^^

These are built-in iteration types that are included in Python's C API, but
provide no additional functions. They are here for completeness.

.. stable-abi-note::

   These objects are part of the :ref:`Stable ABI <stable>`.
   When compiling for Stable ABI 3.16 and above, they are defined as
   macros that call :c:func:`Py_GetConstantBorrowed`.

.. omit-stable-abi-notes::

   .. list-table::
      :widths: auto
      :header-rows: 1

      * * C type
        * Python type
      * * .. c:var:: PyTypeObject PyEnum_Type
        * :py:class:`enumerate`
      * * .. c:var:: PyTypeObject PyFilter_Type
        * :py:class:`filter`
      * * .. c:var:: PyTypeObject PyMap_Type
        * :py:class:`map`
      * * .. c:var:: PyTypeObject PyReversed_Type
        * :py:class:`reversed`
      * * .. c:var:: PyTypeObject PyZip_Type
        * :py:class:`zip`


.. _capi-deprecated-iterator-types:

Soft-deprecated Iterator Types
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. c:var:: PyTypeObject PyByteArrayIter_Type
           PyTypeObject PyBytesIter_Type
           PyTypeObject PyCallIter_Type
           PyTypeObject PyListIter_Type
           PyTypeObject PyListRevIter_Type
           PyTypeObject PySetIter_Type
           PyTypeObject PySeqIter_Type
           PyTypeObject PyTupleIter_Type
           PyTypeObject PyRangeIter_Type
           PyTypeObject PyLongRangeIter_Type
           PyTypeObject PyDictIterKey_Type
           PyTypeObject PyDictRevIterKey_Type
           PyTypeObject PyDictIterValue_Type
           PyTypeObject PyDictRevIterValue_Type
           PyTypeObject PyDictIterItem_Type
           PyTypeObject PyDictRevIterItem_Type
           PyTypeObject PyODictIter_Type

   Type objects for iterators of various built-in objects.

   Do not create instances of these directly; prefer calling
   :c:func:`PyObject_GetIter` instead.

   Note that there is no guarantee that a given built-in type uses a given iterator
   type. For example, iterating over :class:`range` will use one of two iterator
   types depending on the size of the range. Other types may start using a
   similar scheme in the future, without warning.

   The same applies to the following types, which are currently documented
   elsewhere:

   - :c:var:`PyUnicodeIter_Type`

   .. soft-deprecated:: 3.16
