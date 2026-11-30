import h5py

with h5py.File('hardware/components/test21.h5', 'r') as f:
    # List top-level groups/datasets
    print(list(f.keys()))

    # Recursively explore structure
    def print_tree(name, obj):
        print(name, obj)
    f.visititems(print_tree)

    # Read a specific dataset into a numpy array
    data = f['E-Field'][:]
    print(data.shape, data.dtype)