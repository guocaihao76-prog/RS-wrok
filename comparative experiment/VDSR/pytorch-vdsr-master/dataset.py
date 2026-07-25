import torch.utils.data as data
import torch
import h5py

class DatasetFromHdf5(data.Dataset):
    def __init__(self, file_path):
        super(DatasetFromHdf5, self).__init__()
        self.file_path = file_path
        self.h5_file = None
        self.data = None
        self.target = None
        with h5py.File(file_path, 'r') as hf:
            self.length = hf['data'].shape[0]

    def _open_h5(self):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.file_path, 'r')
            self.data = self.h5_file['data']
            self.target = self.h5_file['label']

    def __getitem__(self, index):
        self._open_h5()
        return torch.from_numpy(self.data[index,:,:,:]).float(), torch.from_numpy(self.target[index,:,:,:]).float()
        
    def __len__(self):
        return self.length
