import torch
from torch import nn
import yaml
from torch_geometric.nn import HeteroDictLinear, GraphConv, HeteroConv, Linear, GATConv

###############################################################################
# SymmetryLayer and InverseSymmetryLayer
###############################################################################

class SymmetryLayer(nn.Module):
    """
    Applies a fixed permutation and coefficient multiplication to input features.
    """
    def __init__(self, perm_indices, coeffs, coeff_dim='tendon'):
        super().__init__()
        # Register the permutation indices and coefficients as buffers (non-trainable)
        self.register_buffer("perm", torch.tensor(perm_indices, dtype=torch.long))
        self.register_buffer("coeff", torch.tensor(coeffs, dtype=torch.float))
        self.coeff_dim = coeff_dim

    def forward(self, x):
        # print(x.shape) # testing dim for index_select()
        x_permuted = x.index_select(dim=0, index=self.perm)
        if self.coeff_dim == 'tendon' or self.coeff_dim == 'endcap':
            coeff = self.coeff.view(-1, *([1]*(x_permuted.dim()-1))) # apply on node dim
        elif self.coeff_dim == 'rod':
            coeff = self.coeff.view(*([1]*(x_permuted.dim()-1)), -1) # apply on feature dim
        else:
            raise ValueError("coeff_dim is incorrect")
        return x_permuted * coeff
    
class RodFSymmetryLayer(SymmetryLayer):
    def __init__(self, perm_indices, coeffs, coeff_dim='rod'):
        super().__init__(perm_indices, coeffs, coeff_dim)
        self.register_buffer("internal_perm", torch.tensor([1, 0, 2, 4, 3, 5], dtype=torch.long))

    def forward(self, x):
        x_permuted = super().forward(x)
        return x_permuted.index_select(dim=2, index=self.internal_perm)

class InverseSymmetryLayer(nn.Module):
    """
    Applies the inverse transformation of a symmetry operation.
    Computes the inverse permutation and the inverse of the coefficients.
    """
    def __init__(self, perm_indices, coeffs):
        super().__init__()
        inv_perm = torch.argsort(torch.tensor(perm_indices, dtype=torch.long))
        self.register_buffer("inv_perm", inv_perm)
        self.register_buffer("inv_coeff", 1.0 / torch.tensor(coeffs, dtype=torch.float))

    def forward(self, x):
        inv_coeff = self.inv_coeff.view(-1, 1)
        x_inv = x * inv_coeff
        x_inv = x_inv.index_select(dim=0, index=self.inv_perm)
        return x_inv
    
def apply_batch_symmetry(x, batch, sym_layer):
    """
    Applies a symmetry transformation (using sym_layer) on each graph separately.
    
    Parameters:
        x (Tensor): Node feature tensor of shape (N, f) for the given node type.
        batch (Tensor): Batch vector of shape (N,), with values in {0,1,...,B-1}.
        sym_layer (nn.Module): A SymmetryLayer instance that expects a 2D input 
            of shape (num_nodes_in_graph, f) and returns the permuted tensor.
    
    Returns:
        Tensor of shape (N, f) where the transformation is applied per graph.
    """
    unique_batches = torch.unique(batch)
    output = x.clone()
    for b in unique_batches:
        idx = (batch == b).nonzero(as_tuple=True)[0]
        x_b = x[idx]
        # Check that the number of nodes in this graph matches what the symmetry expects.
        if x_b.shape[0] != sym_layer.perm.shape[0]:
            raise ValueError(
                f"Graph {b} has {x_b.shape[0]} nodes, but expected {sym_layer.perm.shape[0]} for symmetry."
            )
        x_b_sym = sym_layer(x_b)
        output[idx] = x_b_sym
    return output

def apply_batch_inverse_symmetry(x, batch, inv_sym_layer):
    """
    Applies the inverse symmetry transformation on each graph separately.
    
    Parameters:
      x (Tensor): Node feature tensor of shape (N, f) for endcap nodes.
      batch (Tensor): Batch vector of shape (N,), with values in {0,1,...,B-1}.
      inv_sym_layer (nn.Module): An InverseSymmetryLayer that expects a 2D input of shape 
                                 (num_nodes_in_graph, f) and returns the inverse transformed tensor.
    
    Returns:
      Tensor of shape (N, f) where the inverse symmetry is applied per graph.
    """
    unique_batches = torch.unique(batch)
    output = x.clone()
    for b in unique_batches:
        idx = (batch == b).nonzero(as_tuple=True)[0]
        x_b = x[idx]
        # Ensure that the number of nodes in this graph matches what the inverse layer expects.
        if x_b.shape[0] != inv_sym_layer.inv_perm.shape[0]:
            raise ValueError(
                f"Graph {b} has {x_b.shape[0]} nodes, but expected {inv_sym_layer.inv_perm.shape[0]} for inverse symmetry."
            )
        x_b_inv = inv_sym_layer(x_b)
        output[idx] = x_b_inv
    return output

###############################################################################
# MultiSymmetryEquivariantLayer: Applies all symmetry transforms and aggregates
###############################################################################

class MultiSymmetryEquivariantLayer(nn.Module):
    """
    Applies every symmetry transformation to the input features,
    processes each transformed branch via message passing,
    applies the corresponding inverse transformation to bring each branch back to the
    canonical frame, and then aggregates (averages) the outputs.
    """
    def __init__(self, symmetry_keys: dict, group_operator_path: str):
        """
        symmetry_keys: A dict mapping each node type (e.g., "endcap") to a dict that maps
                       each transformation key (e.g., "r", "r2", "f", "fr", "fr2") to a tuple
                       of (perm_yaml_key, refl_yaml_key).
        group_operator_path: Path to the YAML file containing the symmetry parameters.
        """
        super().__init__()
        with open(group_operator_path, 'r') as file:
            group_data = yaml.safe_load(file)
        # Containers that hold symmetry layers, indexed by transformation keys
        self.forward_layers = nn.ModuleDict()
        self.inverse_layers = nn.ModuleDict()
        # Take the first key in symmetry_keys (a node type)
        # And extract the symmetry transformation operators
        arbitrary_node = next(iter(symmetry_keys))
        transformation_keys = symmetry_keys[arbitrary_node].keys()
        for operator in transformation_keys:
            # For each symmetry operation (e.g. "r")
            # create two dictionaries that store forward symmetry and inverse layers for each node type
            node_forward_layers = {}
            node_inverse_layers = {}
            for node_type, key_dict in symmetry_keys.items():
                perm_key, coeff_key = key_dict[operator]
                perm_indices = group_data.get(perm_key, {}).get(operator, None)
                coeffs = group_data.get(coeff_key, {}).get(operator, None)
                if perm_indices is not None and coeffs is not None:
                    if node_type == "rod" and (operator == "f" or operator == "fr" or operator == "fr2"):
                        node_forward_layers[node_type] = RodFSymmetryLayer(perm_indices, coeffs, node_type)
                    else:
                        node_forward_layers[node_type] = SymmetryLayer(perm_indices, coeffs, node_type)
                    # Create inverse transformation only for the endcap node type (the output space)
                    # Here, the output node type is hard coded for the tensegrity robot
                    if node_type == "endcap":
                        node_inverse_layers[node_type] = InverseSymmetryLayer(perm_indices, coeffs)
            self.forward_layers[operator] = nn.ModuleDict(node_forward_layers)
            self.inverse_layers[operator] = nn.ModuleDict(node_inverse_layers)

    def forward(self, data):
        """
        data: A HeteroData object containing node data for each node type.
        process_fn: A function that takes a HeteroData object, processes it (e.g., with message passing),
                    and returns a HeteroData object.
        Returns:
            Aggregated tensor for the endcap type (data[endcap].x) in the canonical frame.
        """
        transformed_list = []
        # Loop over all symmetry operations.
        for operator in self.forward_layers:
            # Clone the HeteroData. (Make sure that your clone does a deep copy for edge_index_dict.)
            data_transformed = data.clone()
            # If edge_index_dict isn't deep-copied by clone, you may need to copy it manually.
            if hasattr(data, "edge_index_dict"):
                data_transformed.edge_index_dict = {
                    et: ei.clone() for et, ei in data.edge_index_dict.items()
                }
            for node_type in data.node_types:
                if node_type in self.forward_layers[operator]:
                    # Check if the node features have a batch attribute.
                    if hasattr(data[node_type], "batch"):
                        data_transformed[node_type].x = apply_batch_symmetry(
                            data[node_type].x, data[node_type].batch, self.forward_layers[operator][node_type]
                        )
                    else:
                        data_transformed[node_type].x = self.forward_layers[operator][node_type](data[node_type].x)
            transformed_list.append((operator, data_transformed))
        return transformed_list



###############################################################################
# HGNN Model with Equivariant Symmetry Handling for HeteroData
###############################################################################

class HGNN_Equivariant(nn.Module):
    """
    HGNN model that integrates symmetry equivariance.
      - Encodes raw node features (stored in data[node_type].x) via an encoder.
      - Processes the features with message passing layers.
      - Uses a MultiSymmetryEquivariantLayer to apply all symmetry transformations,
        then inverse-transform only the target node type ("endcap") and aggregate the outputs.
      - Decodes the canonical output to yield a prediction.
    """
    def __init__(self, hidden_channels: int, num_layers: int, data_metadata: tuple,
                 symmetry_keys: dict, group_operator_path: str,
                 regression: bool=False, activation=nn.ReLU()):
        """
        Parameters:
          hidden_channels: Hidden feature dimension.
          num_layers: Number of message passing layers.
          data_metadata: Tuple (node_types, edge_types) describing your graph.
          symmetry_keys: Dict mapping node types to a dict of transformation keys and YAML key tuples.
          group_operator_path: Path to the YAML file with symmetry parameters.
        """
        super().__init__()
        self.regression = regression
        self.activation = activation
        self.node_types = data_metadata[0]

        # Build the multi-symmetry equivariant layer.
        self.sym_eq_layer = MultiSymmetryEquivariantLayer(symmetry_keys, group_operator_path)

        # Create the first layer encoder to convert features into embeddings
        # HeteroDictLinear() takes node embeddings of various types and maps each to 
        # a hidden_channels embedding size. 
        # -1 indicates it dynamically infers input feature size
        self.encoder = HeteroDictLinear(-1, hidden_channels, self.node_types)
        self.encoder_mlp = nn.ModuleDict({
            nt: nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels)
            ) for nt in self.node_types
        })
        self.bn_encoder = nn.ModuleDict({
            nt: nn.BatchNorm1d(hidden_channels) for nt in self.node_types
        })
        self.dropout = nn.Dropout(p=0.5)

        # Create a convolution for each layer
        self.convs = nn.ModuleList() # A list of convolutional layers
        self.convs_bn = nn.ModuleList()
        for _ in range(num_layers):
            conv_dict = {}
            for edge_connection in data_metadata[1]:
                # Edge-level aggregation (First level)
                # Messages from connected nodes are aggregated independently for each edge type
                # Aggregate messages from neighbors
                conv_dict[edge_connection] = GraphConv(hidden_channels, hidden_channels, aggr='add')
            # HeteroConv manages multiple types of edges in the graph
            # Node-level aggregation (Second level)
            # Sum the outputs from the first level across different edge types to incorporate all types
            # of interations into the final node representation
            conv = HeteroConv(conv_dict, aggr='sum') 
            self.convs.append(conv)
            bn_dict = nn.ModuleDict({nt: nn.BatchNorm1d(hidden_channels) for nt in self.node_types})
            self.convs_bn.append(bn_dict)

        # Create the final linear layer (Decoder) -> Just for nodes of type "endcap"
        # For contact probability logits
        # One for prob of contact; One for prob of no-contact 
        self.out_channels_per_foot = 1 if self.regression else 2
        self.decoder = Linear(hidden_channels, self.out_channels_per_foot)


    def forward(self, data):
        """
        data: a HeteroData object containing node features in data[node_type].x.
        edge_index_dict: implicitly available as data.edge_index_dict or constructed externally.
        """
        sym_transforms = self.sym_eq_layer(data)
        branch_outputs = []
        for operator, branch_data in sym_transforms:
            # print(operator)
            x_dict = {}
            for nt in branch_data.node_types:
                x = branch_data[nt].x
                if x.dim() == 3:
                    n, h, f = x.shape
                    x_dict[nt] = x.reshape(n, h * f)
                else:
                    x_dict[nt] = x
            # TODO: deocde the x_dict here
            # TODO: implement own netwrok between here.
            # print("====== x_dict ======\n", x_dict.keys())
            # print(x_dict["endcap"].shape) # batch_size x 6, 1
            # print(x_dict["tendon"].shape) # batch_size x 9, 100
            # print(x_dict["rod"].shape)    # batch_size x 3, 300
            
            
            encoded = self.encoder(x_dict)
            for nt in encoded:
                encoded[nt] = self.activation(self.bn_encoder[nt](encoded[nt]))
                encoded[nt] = self.encoder_mlp[nt](encoded[nt])
                encoded[nt] = self.dropout(encoded[nt])
            for nt in branch_data.node_types:
                branch_data[nt].x = encoded[nt]

            x_in = {nt: branch_data[nt].x for nt in branch_data.node_types}
            for i, conv in enumerate(self.convs):
                x_new = conv(x_in, branch_data.edge_index_dict)
                x_in = {nt: self.activation(self.convs_bn[i][nt](x_new[nt])) for nt in x_new}
            for nt in branch_data.node_types:
                branch_data[nt].x = x_in[nt]
            branch_out = self.decoder(branch_data["endcap"].x)
            inv_sym_layer = self.sym_eq_layer.inverse_layers[operator]["endcap"]
            
            batch_size = None
            if hasattr(data["endcap"], "batch"):
                batch_size = int(data["endcap"].batch.shape[0]/6)
                branch_out_inv = apply_batch_inverse_symmetry(branch_out, data["endcap"].batch, inv_sym_layer)
            else:
                batch_size = 1
                branch_out_inv = inv_sym_layer(branch_out)
                
            branch_out_inv = torch.reshape(branch_out_inv.squeeze(), (batch_size, 6, 2))
            branch_outputs.append(branch_out_inv)

        # TODO: implement own network between here
        logits_stacked = torch.stack(branch_outputs, dim=0).permute(1, 0, 2, 3) # (B, 6, 6, 2)
        margin = logits_stacked[..., 1] - logits_stacked[..., 0] # (B, 6, 6) 
        margin = margin ** 2
        branch_scores = torch.sum(margin, dim=1) # (B, 6) # dim 1 represents the 6 branches
        
        weights = torch.softmax(branch_scores / 0.1, dim=1) # (B, 6)
        weights = weights.unsqueeze(-1).unsqueeze(-1) # (B, 6, 1, 1)
        weighted_output = logits_stacked * weights # (B, 6, 6, 2)
        weighted_output = torch.sum(weighted_output, dim=1) # (B, 6, 2) # deminied 6 branches
        
        # weighted_output, _ = torch.max(stacked, dim=1)  # (B, 6, 6, 2)
        
        return weighted_output
    
###############################################################################
# Test Functions
###############################################################################

def test_symmetry_layers():
    x = torch.tensor([
            [[ 1.0,  2.0,  3.0,  4.0],
            [ 5.0,  6.0,  7.0,  8.0],
            [ 9.0, 10.0, 11.0, 12.0]],
            [[13.0, 14.0, 15.0, 16.0],
            [17.0, 18.0, 19.0, 20.0],
            [21.0, 22.0, 23.0, 24.0]]
        ])
        
    # Set permutation for 3 nodes and coefficients for 4 features.
    perm_indices = [2, 0, 1]        # Reorder nodes: node2, node0, node1.
    coeffs = [1.0, 1.0, 1.0, 1.0]     # No scaling change.
    
    # Create the symmetry layers.
    sym_layer = SymmetryLayer(perm_indices, coeffs)
    inv_sym_layer = InverseSymmetryLayer(perm_indices, coeffs)
    
    # Apply the forward transformation.
    x_transformed = sym_layer(x)
    # Then apply the inverse transformation.
    x_recovered = inv_sym_layer(x_transformed)
    
    # Print results.
    print("Original x:")
    print(x)
    print("\nAfter forward transformation:")
    print(x_transformed)
    print("\nAfter inverse transformation (recovered x):")
    print(x_recovered)
    print("\nDifference (original x - recovered x):")
    print(x - x_recovered)

###############################################################################
# Example Usage
###############################################################################
if __name__ == "__main__":
    data_metadata = (
        ['endcap', 'tendon', 'rod'],
        [('rod', 'connect', 'endcap'),
         ('endcap', 'connect', 'rod'),
         ('tendon', 'connect', 'endcap'),
         ('endcap', 'connect', 'tendon')]
    )
    
    symmetry_keys = {
    "tendon": {
         "identity": ("permutation_Q_ts", "coeff_Q_ts"),
         "r": ("permutation_Q_ts", "coeff_Q_ts"),
         "r2": ("permutation_Q_ts", "coeff_Q_ts"),
         "f": ("permutation_Q_ts", "coeff_Q_ts"),
         "fr": ("permutation_Q_ts", "coeff_Q_ts"),
         "fr2": ("permutation_Q_ts", "coeff_Q_ts")
    },
    "rod": {
         "identity": ("permutation_Q_rod", "coeff_Q_rod"),
         "r": ("permutation_Q_rod", "coeff_Q_rod"),
         "r2": ("permutation_Q_rod", "coeff_Q_rod"),
         "f": ("permutation_Q_rod", "coeff_Q_rod"),
         "fr": ("permutation_Q_rod", "coeff_Q_rod"),
         "fr2": ("permutation_Q_rod", "coeff_Q_rod")
    },
    "endcap": {
         "identity": ("permutation_Q_es", "coeff_Q_es"),
         "r": ("permutation_Q_es", "coeff_Q_es"),
         "r2": ("permutation_Q_es", "coeff_Q_es"),
         "f": ("permutation_Q_es", "coeff_Q_es"),
         "fr": ("permutation_Q_es", "coeff_Q_es"),
         "fr2": ("permutation_Q_es", "coeff_Q_es")
    }
    }
    test_symmetry_layers()