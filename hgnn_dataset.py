import torch
import numpy as np

from torch_geometric.data import Dataset, HeteroData
from utils.graphParser import HeteroRobotGraph, create_robot_graph

class DatasetGNN(Dataset):
    """
    Dataset class that takes in robotic datasets with proprioceptive
    input information and ground truth labels. 
    """
    def __init__(self, file_path, history_length: int = 50, normalize: bool = False, transform=None, pre_transform=None, pre_filter=None):
        """
        Parameters:
                file_path: The path to where the dataset is found.
                history_length (int): The length of the history of inputs to use
                    for our graph entries.
                normalize (bool): If true, each individual 'HeteroData' 
                    object will return each of the node inputs normalized across the
                    time domain, specifically only for the `history_length` considered
                    in the current entry. The normalization is unique per node input, and 
                    unique per specific dataset entry.
        """
        super().__init__(file_path, transform, pre_transform, pre_filter)
        
        self.data = []
        with open(file_path, 'r') as file:
            for line in file:
                values = [float(x) for x in line.split()]
                imu_data = values[1:19]
                tendon_length = values[19:28]
                label = tuple(int(round(x)) for x in values[34:])
                self.data.append([imu_data, tendon_length, label])
                
        # debug: for filtering invalid labels
        valid_label_path = "data/valid_labels.txt"
        self.valid_labels = set()
        if valid_label_path is not None:
            with open(valid_label_path, 'r') as f:
                for line in f:
                    label = tuple(int(x) for x in line.strip().split())
                    self.valid_labels.add(label)

        self.data = []
        invalid_count = 0
        with open(file_path, 'r') as file:
            for line in file:
                values = [float(x) for x in line.split()]
                imu_data = values[1:19]
                tendon_length = values[19:28]
                label = tuple(int(round(x)) for x in values[34:])
                if valid_label_path is None or label in self.valid_labels:
                    self.data.append([imu_data, tendon_length, label])
                else:
                    invalid_count += 1
        print(f"{invalid_count} invalid labels are filtered.")

        self.history_length = history_length
        self.length = len(self.data) - self.history_length + 1

        self.robotGraph = create_robot_graph()
        self.name_to_graph_index_rod = self.robotGraph.get_node_name_to_index_dict_by_type('rod')
        self.name_to_graph_index_tendon = self.robotGraph.get_node_name_to_index_dict_by_type('tendon')
        self.name_to_graph_index_endcap = self.robotGraph.get_node_name_to_index_dict_by_type('endcap')

        self.normalize = normalize

        # Precompute values for variables_to_use
        lin_acc, ang_vel, td_length, contact_labels = self.load_data(0)
        self.variables_to_use_all = self.find_variables_to_use([lin_acc, ang_vel, td_length])
        self.variables_to_use_rod = self.find_variables_to_use([lin_acc, ang_vel])
        self.variables_to_use_tendon = self.find_variables_to_use([td_length])
        self.variables_to_use_endcap = []

        # Premake the tensors for edge attributes and connection
        re, er, te, et = self.robotGraph.get_edge_index_matrices()
        self.re = torch.tensor(re, dtype=torch.long)
        self.er = torch.tensor(er, dtype=torch.long)
        self.te = torch.tensor(te, dtype=torch.long)
        self.et = torch.tensor(et, dtype=torch.long)

        re_attr, er_attr, te_attr, et_attr = self.robotGraph.get_edge_attr_matrices()
        self.re_attr = torch.tensor(re_attr, dtype=torch.float32)
        self.er_attr = torch.tensor(er_attr, dtype=torch.float32)
        self.te_attr = torch.tensor(te_attr, dtype=torch.float32)
        self.et_attr = torch.tensor(et_attr, dtype=torch.float32)
        
        # Precompute feature matrix sizes for HGNN
        self.num_nodes = self.robotGraph.get_num_nodes_by_type()
        self.rod_width = len(self.variables_to_use_rod) * 3 * self.history_length
        self.tendon_width = len(self.variables_to_use_tendon) * self.history_length
        self.endcap_width = 1
        if self.rod_width <= 0: self.rod_width = 1
        if self.tendon_width <= 0: self.tendon_width = 1

    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        return self.get_helper_hetero_gnn(idx)
    
    # ================================================================
    # ===================== DATASET PROPERTIES =======================
    # ================================================================
    def len(self):
        """
        Returns the number of dataset entries.
        Note that this changes depending on the
        self.history_length parameter.
        """
        return self.length
    def get_data_metadata(self) -> tuple:
        node_types = ['endcap', 'tendon', 'rod']
        edge_types = [('rod', 'connect', 'endcap'),
                      ('endcap', 'connect', 'rod'),
                      ('tendon', 'connect', 'endcap'),
                      ('endcap', 'connect', 'tendon')]
        return (node_types, edge_types)
    
    # ================================================================
    # ======================== DATA LOADING ==========================
    # ================================================================
    def load_data(self, seq_num: int):
        """
        Loads data from the dataset at the provided sequence number.

        Normalize the data if self.normalize was set as True.
        We calculate the standard deviation for this normalization 
        using Bessel's correction (n-1 used instead of n).

        Parameters:
            seq_num (int): The sequence number of the txt file
                whose data should be loaded.

        Returns:
            Same values as load_data_at_dataset_seq().
        """
        lin_acc, ang_vel, td_length, contact_labels = self.load_data_at_dataset_seq(seq_num)

        norm_arrs = [None, None, None]
        if self.normalize:
            # Normalize all data except the labels
            to_normalize_array = [lin_acc, ang_vel, td_length]
            for i, array in enumerate(to_normalize_array):
                if (array is not None) and (array.shape[0] > 1):
                    array_tensor = torch.from_numpy(array)
                    std = torch.std(array_tensor, dim=0, correction=1)
                    std[std == 0] = 1.0  # prevent division by zero
                    norm_arrs[i] = ((array_tensor - torch.mean(array_tensor, dim=0)) / std).nan_to_num(0.0)

            return norm_arrs[0], norm_arrs[1], norm_arrs[2], contact_labels 
        else:
            return lin_acc, ang_vel, td_length, contact_labels


    def load_data_at_dataset_seq(self, seq_num: int):
        # lin_acc = np.array([self.data[i][0][:3] for i in range(seq_num, seq_num + self.history_length)]).reshape(self.history_length, 3)
        # ang_vel = np.array([self.data[i][0][3:6] for i in range(seq_num, seq_num + self.history_length)]).reshape(self.history_length, 3)
        # First, convert the selected sequence of data samples into an array
        # and reshape each sample from 18 to (3 IMUs, 6 values per IMU)
        imu_seq = np.array([
            self.data[i][0] for i in range(seq_num, seq_num + self.history_length)
        ]).reshape(self.history_length, 3, 6)
        # Now, extract lin_acc and ang_vel.
        # For lin_acc, take the first 3 columns of each IMU (shape becomes (history_length, 3, 3)),
        # then reshape to combine the IMU dimension into one axis (resulting in (history_length, 9))
        lin_acc = imu_seq[:, :, :3].reshape(self.history_length, -1)
        # Similarly, for ang_vel, take the last 3 columns of each IMU.
        ang_vel = imu_seq[:, :, 3:].reshape(self.history_length, -1)

        # Extract the 9 tendon lengths
        td_length = np.array([self.data[i][1][:9] for i in range(seq_num, seq_num + self.history_length)]).reshape(self.history_length, 9)
        
        # grabs the most recent contact label within the specified history range
        contact_labels = np.squeeze(np.array([self.data[i][2] for i in range(seq_num, seq_num + self.history_length)])[-1])
        
        return lin_acc, ang_vel, td_length, contact_labels

    # ================================================================
    # =================== GET METHOD AND HELPERS =====================
    # ================================================================
    def get_helper_hetero_gnn(self, idx):
        """
        Get a dataset entry using a Heterogeneous GNN model.
        """
        # Create a Heterogenous Data object
        data = HeteroData()

        # Set the edge matrices
        data['rod', 'connect', 'endcap'].edge_index = self.re
        data['endcap', 'connect', 'rod'].edge_index = self.er
        data['tendon', 'connect', 'endcap'].edge_index = self.te
        data['endcap', 'connect', 'tendon'].edge_index = self.et

        # Set the edge attributes
        data['rod', 'connect', 'endcap'].edge_attr = self.re_attr
        data['endcap', 'connect', 'rod'].edge_attr = self.er_attr
        data['tendon', 'connect', 'endcap'].edge_attr = self.te_attr
        data['endcap', 'connect', 'tendon'].edge_attr = self.et_attr

        # Store the total number of nodes
        data.num_nodes = self.robotGraph.get_num_nodes()

        # Create the feature matrices
        endcap_x = torch.ones((self.num_nodes[0], self.endcap_width), dtype=torch.float32)
        tendon_x = torch.ones((self.num_nodes[1], self.history_length, len(self.variables_to_use_tendon)), dtype=torch.float32)
        # rod_features = number of variables * 3 (since each IMU contributes 3 values)
        rod_features = len(self.variables_to_use_rod) * 3
        rod_x = torch.ones((self.num_nodes[2], self.history_length, rod_features), dtype=torch.float32)


        # Load the data for this entry
        lin_acc, ang_vel, td_length, contact_labels = self.load_data(idx)

        # For each endcap specified
        for i in range(self.num_nodes[0]):
            endcap_x[i] = torch.zeros(1)
        
        # For each tendon specified
        tendon_data = [td_length]
        for i in range(self.num_nodes[1]):
            # Start with an empty tensor of shape (history_length, 0)
            final_input = torch.empty((self.history_length, 0), dtype=torch.float32)
            for k in self.variables_to_use_tendon:
                # Extract the i-th column for variable k; shape becomes (history_length,)
                var_data = tendon_data[k][:, i].clone().detach().to(dtype=torch.float32).unsqueeze(1)
                # Concatenate along the feature dimension (axis=1)
                final_input = torch.cat((final_input, var_data), dim=1)
            tendon_x[i] = final_input

        # For each rod specified
        rod_data = [lin_acc, ang_vel]
        for i in range(self.num_nodes[2]):
            final_input = torch.empty((self.history_length, 0), dtype=torch.float32)
            for k in self.variables_to_use_rod:
                # Extract slice for rod i with shape (history_length, 3)
                tensor_slice = rod_data[k][:, 3*i:3*i+3].clone().detach().to(dtype=torch.float32)
                # Concatenate along the feature dimension
                final_input = torch.cat((final_input, tensor_slice), dim=1)
            rod_x[i] = final_input
        
        # Make the labels
        data.y = torch.tensor(contact_labels, dtype=torch.float32)

        # Save the matrices into the HeteroData Object
        data['endcap'].x = endcap_x
        data['tendon'].x = tendon_x
        data['rod'].x = rod_x
        # data['tendon'].x = tendon_x.permute(1, 0, 2)
        # data['rod'].x = rod_x.permute(1, 0, 2)
        # print(f'data["tendon"].x: {data["tendon"].x.shape}\ndata["rod"].x: {data["rod"].x.shape}\ndata["endcap"].x: {data["endcap"].x.shape}')
        # print(f'Contact label: {data.y}')
        # print(f"node types: {data.node_types}")
        # print(data.edge_index_dict)
        return data

    def find_variables_to_use(self, variables_to_check: list[list]) -> np.array:
        """
        This helper method takes in a list, and checks each entry. Each entry
        that isn't None gets its correponding index appended to the return
        value. This allows methods to know which variables are available for
        use from the load_data_sorted() method.
        """
        variables_to_use = []
        for i, variable in enumerate(variables_to_check):
            if variable is not None:
                variables_to_use.append(i)
        variables_to_use = np.array(variables_to_use)
        return variables_to_use


def main():
    data = DatasetGNN(file_path='data/imu-tendon-contact-100hz.txt', normalize=False)
    data.get_helper_hetero_gnn(0)

if __name__ == "__main__":
    main()
