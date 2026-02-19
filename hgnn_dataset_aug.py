import torch
import numpy as np
import yaml

from torch_geometric.data import Dataset, HeteroData
from utils.graphParser import HeteroRobotGraph, create_robot_graph

class DatasetGNN(Dataset):
    """
    Dataset class that takes in robotic datasets with proprioceptive
    input information and ground truth labels.
    """
    def __init__(self, file_path, history_length: int = 2, normalize: bool = False,
                 symmetry_op: str = "identity", config_path: str = "models/tensegrity-symmetry-config.yaml",
                 transform=None, pre_transform=None, pre_filter=None):
        super().__init__(file_path, transform, pre_transform, pre_filter)
        
        self.data = []
        with open(file_path, 'r') as file:
            for line in file:
                values = [float(x) for x in line.split()]
                imu_data = values[1:19]
                tendon_length = values[19:28]
                label = tuple(int(round(x)) for x in values[34:])
                self.data.append([imu_data, tendon_length, label])

        # valid_label_path = "data/valid_labels.txt"
        # self.valid_labels = set()
        # if valid_label_path is not None:
        #     with open(valid_label_path, 'r') as f:
        #         for line in f:
        #             label = tuple(int(x) for x in line.strip().split())
        #             self.valid_labels.add(label)

        # self.data = []
        # invalid_count = 0
        # with open(file_path, 'r') as file:
        #     for line in file:
        #         values = [float(x) for x in line.split()]
        #         imu_data = values[1:19]
        #         tendon_length = values[19:28]
        #         label = tuple(int(round(x)) for x in values[34:])
        #         if valid_label_path is None or label in self.valid_labels:
        #             self.data.append([imu_data, tendon_length, label])
        #         else:
        #             invalid_count += 1
        # print(f"{invalid_count} invalid labels are filtered.")

        self.history_length = history_length
        self.length = len(self.data) - self.history_length + 1

        self.robotGraph = create_robot_graph()
        self.name_to_graph_index_rod = self.robotGraph.get_node_name_to_index_dict_by_type('rod')
        self.name_to_graph_index_tendon = self.robotGraph.get_node_name_to_index_dict_by_type('tendon')
        self.name_to_graph_index_endcap = self.robotGraph.get_node_name_to_index_dict_by_type('endcap')

        self.normalize = normalize

        self.symmetry_op = symmetry_op
        with open(config_path, 'r') as f:
            self.sym_config = yaml.safe_load(f)

        lin_acc, ang_vel, td_length, contact_labels = self.load_data(0)
        self.variables_to_use_all = self.find_variables_to_use([lin_acc, ang_vel, td_length])
        self.variables_to_use_rod = self.find_variables_to_use([lin_acc, ang_vel])
        self.variables_to_use_tendon = self.find_variables_to_use([td_length])
        self.variables_to_use_endcap = []

        re, er, te, et = self.robotGraph.get_edge_index_matrices()
        self.re = torch.tensor(re, dtype=torch.long)
        self.er = torch.tensor(er, dtype=torch.long)
        self.te = torch.tensor(te, dtype=torch.long)
        self.et = torch.tensor(et, dtype=torch.long)

        re_attr, er_attr, te_attr, et_attr = self.robotGraph.get_edge_attr_matrices()
        self.re_attr = torch.tensor(re_attr, dtype=torch.float64)
        self.er_attr = torch.tensor(er_attr, dtype=torch.float64)
        self.te_attr = torch.tensor(te_attr, dtype=torch.float64)
        self.et_attr = torch.tensor(et_attr, dtype=torch.float64)
        
        self.num_nodes = self.robotGraph.get_num_nodes_by_type()
        self.rod_width = len(self.variables_to_use_rod) * 3  
        self.tendon_width = len(self.variables_to_use_tendon) * self.history_length
        self.endcap_width = len(self.variables_to_use_endcap) * self.history_length
        if self.rod_width <= 0: self.rod_width = 1
        if self.tendon_width <= 0: self.tendon_width = 1

    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        return self.get_helper_hetero_gnn(idx)
    
    def get_data_metadata(self) -> tuple:
        node_types = ['endcap', 'tendon', 'rod']
        edge_types = [('rod', 'connect', 'endcap'),
                      ('endcap', 'connect', 'rod'),
                      ('tendon', 'connect', 'endcap'),
                      ('endcap', 'connect', 'tendon')]
        return (node_types, edge_types)
    
    def load_data(self, seq_num: int):
        lin_acc, ang_vel, td_length, contact_labels = self.load_data_at_dataset_seq(seq_num)
        norm_arrs = [None, None, None]
        if self.normalize:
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
        imu_seq = np.array([
            self.data[i][0] for i in range(seq_num, seq_num + self.history_length)
        ]).reshape(self.history_length, 3, 6)
        lin_acc = imu_seq[:, :, :3].reshape(self.history_length, -1)
        ang_vel = imu_seq[:, :, 3:].reshape(self.history_length, -1)
        td_length = np.array([self.data[i][1][:9] for i in range(seq_num, seq_num + self.history_length)]).reshape(self.history_length, 9)
        contact_labels = np.squeeze(np.array([self.data[i][2] for i in range(seq_num, seq_num + self.history_length)])[-1])
        return lin_acc, ang_vel, td_length, contact_labels

    def _apply_symmetry(self, x, node_type: str):
        if node_type == "tendon":
            perm = self.sym_config["permutation_Q_ts"].get(self.symmetry_op, None)
            coeff = self.sym_config["coeff_Q_ts"].get(self.symmetry_op, None)
        elif node_type == "rod":
            perm = self.sym_config["permutation_Q_rod"].get(self.symmetry_op, None)
            coeff = self.sym_config["coeff_Q_rod"].get(self.symmetry_op, None)
        elif node_type == "endcap":
            perm = self.sym_config["permutation_Q_es"].get(self.symmetry_op, None)
            coeff = self.sym_config["coeff_Q_es"].get(self.symmetry_op, None)
        elif node_type == "label":   
            perm = self.sym_config["permutation_Q_ls"].get(self.symmetry_op, None)
            coeff = self.sym_config["coeff_Q_ls"].get(self.symmetry_op, None)
        else:
            return x
        if perm is None or coeff is None:
            return x
        perm_tensor = torch.tensor(perm, dtype=torch.long, device=x.device)
        if node_type == "label":
            if x.dim() != 1 or x.shape[0] != len(perm):
                return x
            x_sym = x.index_select(dim=0, index=perm_tensor) 
        elif node_type == "rod":
            if x.dim() != 3 or x.shape[0] != len(perm):
                return x
            coeff_tensor = torch.tensor(coeff, dtype=x.dtype, device=x.device).view(1, 1, -1)
            x_sym = x.index_select(dim=0, index=perm_tensor) * coeff_tensor
            if self.symmetry_op in ["f", "fr", "fr2"]:
                internal_perm = torch.tensor([1, 0, 2, 4, 3, 5], dtype=torch.long, device=x.device)
                x_sym = x_sym.index_select(dim=2, index=internal_perm)
        else:
            if x.dim() != 2 or x.shape[0] != len(perm):
                return x
            coeff_tensor = torch.tensor(coeff, dtype=x.dtype, device=x.device).unsqueeze(1)
            x_sym = x.index_select(dim=0, index=perm_tensor) * coeff_tensor
        return x_sym

    def get_helper_hetero_gnn(self, idx):
        data = HeteroData()

        data['rod', 'connect', 'endcap'].edge_index = self.re
        data['endcap', 'connect', 'rod'].edge_index = self.er
        data['tendon', 'connect', 'endcap'].edge_index = self.te
        data['endcap', 'connect', 'tendon'].edge_index = self.et

        data['rod', 'connect', 'endcap'].edge_attr = self.re_attr
        data['endcap', 'connect', 'rod'].edge_attr = self.er_attr
        data['tendon', 'connect', 'endcap'].edge_attr = self.te_attr
        data['endcap', 'connect', 'tendon'].edge_attr = self.et_attr

        data.num_nodes = self.robotGraph.get_num_nodes()

        endcap_x = torch.ones((self.num_nodes[0], self.endcap_width), dtype=torch.float64)
        tendon_x = torch.ones((self.num_nodes[1], self.tendon_width), dtype=torch.float64)
        rod_x = torch.empty((self.num_nodes[2], self.history_length, self.rod_width), dtype=torch.float64)

        lin_acc, ang_vel, td_length, contact_labels = self.load_data(idx)

        tendon_data = [td_length]
        for i in range(self.num_nodes[1]):
            final_input = torch.ones((0), dtype=torch.float64)
            for k in self.variables_to_use_tendon:
                final_input = torch.cat((final_input,
                                        tendon_data[k][:, i].reshape(-1).clone().detach().to(dtype=torch.float64)),
                                        dim=0)
            tendon_x[i] = final_input

        rod_data = [lin_acc, ang_vel]
        for i in range(self.num_nodes[2]):
            final_inputs = []
            for k in self.variables_to_use_rod:
                data_slice = rod_data[k][:, 3*i:3*i+3]
                final_inputs.append(data_slice.clone().detach().to(dtype=torch.float64))
            rod_x[i] = torch.cat(final_inputs, dim=1)

        data.y = torch.tensor(contact_labels, dtype=torch.float64)
        data.y = self._apply_symmetry(data.y, "label")

        endcap_x = self._apply_symmetry(endcap_x, "endcap")
        tendon_x = self._apply_symmetry(tendon_x, "tendon")
        rod_x = self._apply_symmetry(rod_x, "rod")
        rod_x = rod_x.transpose(1, 2).flatten(start_dim=1)

        data['endcap'].x = endcap_x
        data['tendon'].x = tendon_x
        data['rod'].x = rod_x
        # print(f'data["tendon"].x: {data["tendon"].x}\ndata["rod"].x: {data["rod"].x}\ndata["endcap"].x: {data["endcap"].x}')
        # print(data.y)
        return data


    def find_variables_to_use(self, variables_to_check: list) -> np.array:
        variables_to_use = []
        for i, variable in enumerate(variables_to_check):
            if variable is not None:
                variables_to_use.append(i)
        return np.array(variables_to_use)

# def main():
#     data = DatasetGNN(file_path='data/test.txt', history_length=2, normalize=False, symmetry_op="identity")
#     sample = data.get_helper_hetero_gnn(0)

# if __name__ == "__main__":
#     main()
