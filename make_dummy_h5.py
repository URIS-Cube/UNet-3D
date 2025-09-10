import h5py
import numpy as np

def create_dummy_h5(path, z=11, y=21, x=21, channels=1, n_classes=1):
    """
    生成一个假的 3D 训练/验证 HDF5 文件
    raw : (C, Z, Y, X)
    label: (Z, Y, X)  单类 0/1 或 0..n_classes-1
    """
    raw = np.random.rand(channels, z, y, x).astype(np.float32)
    if n_classes == 1:
        label = np.random.randint(0, 2, (z, y, x)).astype(np.uint8)
    else:
        label = np.random.randint(0, n_classes, (z, y, x)).astype(np.uint8)

    with h5py.File(path, 'w') as f:
        f.create_dataset('raw', data=raw, compression='gzip')
        f.create_dataset('label', data=label, compression='gzip')
    print(f'Created {path}  raw:{raw.shape}  label:{label.shape}')

# 生成训练/验证各一份
create_dummy_h5('train.h5', z=11, y=21, x=21, channels=1, n_classes=5)
create_dummy_h5('val.h5',   z=11, y=21, x=21, channels=1, n_classes=5)