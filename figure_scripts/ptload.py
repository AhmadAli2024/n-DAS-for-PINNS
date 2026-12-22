"""Safe loader for PyTorch state_dict checkpoints (zip format) without torch.
Only whitelisted globals are allowed; nothing from the file is executed."""
import io, pickle, zipfile, collections
import numpy as np

_DTYPES = {'DoubleStorage': np.float64, 'FloatStorage': np.float32,
           'LongStorage': np.int64, 'IntStorage': np.int32,
           'HalfStorage': np.float16, 'BoolStorage': np.bool_}

def load_state_dict(path):
    z = zipfile.ZipFile(path)
    pkl = [n for n in z.namelist() if n.endswith('data.pkl')][0]
    prefix = pkl[:-len('data.pkl')]
    order = z.read(prefix + 'byteorder').decode().strip() if (prefix + 'byteorder') in z.namelist() else 'little'
    assert order == 'little', order

    def rebuild(storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
        it = storage.itemsize
        a = np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size),
                                            strides=tuple(s * it for s in stride))
        return np.array(a)

    class U(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'collections' and name == 'OrderedDict':
                return collections.OrderedDict
            if module == 'torch._utils' and name == '_rebuild_tensor_v2':
                return rebuild
            if module == 'torch' and name in _DTYPES:
                return ('dtype', _DTYPES[name])
            raise pickle.UnpicklingError(f'blocked global {module}.{name}')
        def persistent_load(self, pid):
            kind, stype, key, loc, numel = pid
            assert kind == 'storage'
            return np.frombuffer(z.read(prefix + 'data/' + key), dtype=stype[1])

    return U(io.BytesIO(z.read(pkl))).load()
