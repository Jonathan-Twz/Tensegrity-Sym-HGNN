import numpy as np

"""
Tensegrity Nodes:
Endcaps: s0, s1, s2, s3, s4, s5
Tendons: t02, t03, t04, t13, t14, t15, t24, t25, t35
"""
class HeteroRobotGraph():

    class Node():
        def __init__(self, name: str, type: str, edge_parents: list[str], edge_children: list[str]):
            self.name = name
            self.type = type
            self.edge_parents: list[str] = edge_parents
            self.edge_children: list[str] = edge_children
        
        def get_node_type(self):
            return self.type

    class Edge():
        def __init__(self, name, parent: str, child: str):
            self.name = name
            self.parent = parent
            self.child = child

        def get_connection(self):
            return self.parent, self.child

    def __init__(self):
        self.nodes = []
        self.edges = []

    def get_list_of_node_types(self):
        """
        Returns a list of all node types
        """
        return ['endcap', 'tendon', 'rod']
    
    def add_nodes(self, nodes: list[Node]):
        for node in nodes:
            self.nodes.append(node)
    
    def add_edge(self, edge: Edge):
        self.edges.append(edge)

    def get_num_nodes(self):
        return len(self.nodes)
    
    def get_node(self, node_name):
        """
        Helper function that returns a node based
        on the name provided. If no node with the
        name is found, None is returned.

        Parameters:
            node_name (str): Name of the node to return.
        """
        for node in self.nodes:
            if node.name == node_name:
                return node
        return None

    def display_graph_info(self):
        """
        Helper function that displays information about the robot
        graph on the command line in a readable format.
        """
        print("============ Displaying Tensegrity Node Information: ============")

        num_list = self.get_num_nodes_by_type()
        print(f'# Endcaps: {num_list[0]}\n# Tendons: {num_list[1]}\n# Rod: {num_list[2]}')

        print(f'Endcap indices: {self.get_node_name_to_index_dict_by_type("endcap")}')
        print(f'Tendon indices: {self.get_node_name_to_index_dict_by_type("tendon")}')
        print(f'Rod indices: {self.get_node_name_to_index_dict_by_type("rod")}')

        print("============ Displaying Tensegrity Edge Information: ============")
        print(f'# Edges: {len(self.edges)}')
        print(f'Edges: {self.get_edge_names()}')
        rod_to_endcap_matrix, endcap_to_rod_matrix, tendon_to_endcap_matrix, endcap_to_tendon_matrix = self.get_edge_index_matrices()
        print(f'["rod", "connect", "endcap"].edge_index:\n{rod_to_endcap_matrix}')
        print(f'["endcap", "connect", "rod"].edge_index:\n{endcap_to_rod_matrix}')
        print(f'["tendon", "connect", "endcap"].edge_index:\n{tendon_to_endcap_matrix}')
        print(f'["endcap", "connect", "tendon"].edge_index:\n{endcap_to_tendon_matrix}')
        rod_to_endcap_attr_matrix, endcap_to_rod_attr_matrix, tendon_to_endcap_attr_matrix, endcap_to_tendon_attr_matrix = self.get_edge_attr_matrices()
        print(f'["rod", "connect", "endcap"].edge_attr:\n{rod_to_endcap_attr_matrix}')
        print(f'["endcap", "connect", "rod"].edge_attr:\n{endcap_to_rod_attr_matrix}')
        print(f'["tendon", "connect", "endcap"].edge_attr:\n{tendon_to_endcap_attr_matrix}')
        print(f'["endcap", "connect", "tendon"].edge_attr:\n{endcap_to_tendon_attr_matrix}')


    def get_nodes_by_type(self) -> list[list[Node]]:
        """
        Organizes each node into a type with nodes of its same
        type.

        Returns:
            list[list[Node]]: The outer list holds as many lists
                as there are types, and each inner list holds
                all of the nodes of that particular type.
        """
        types = self.get_list_of_node_types()
        nodes = []
        for type in types:
            nodes_of_type = []
            for node in self.nodes:
                if node.get_node_type() == type:
                    nodes_of_type.append(node)
            nodes.append(nodes_of_type)
        return nodes

    def get_num_nodes_by_type(self) -> list[int]:
        """
        Returns the number of each node type
        """
        nodes = self.get_nodes_by_type()
        nums = []
        for node_list in nodes:
            nums.append(len(node_list))
        return nums
    
    def get_node_name_to_index_dict(self):
        """
        Return a dictionary that maps the node name to its
        index in its own type.

        Returns:
            (dict{int: str}): A dictionary that maps node name
                to index.
        """
        all_lists = []
        for nodes_by_type in self.get_nodes_by_type():
            nodes_names_by_type = [x.name for x in nodes_by_type]
            all_lists = all_lists + list(zip(nodes_names_by_type, range(len(nodes_by_type))))
        return dict(all_lists)

    def get_node_name_to_index_dict_by_type(self, type):
        """
        Return a type-dependent dictionary that maps the node name to its
        index in its own type.

        Returns:
            (dict{int: str}): A dictionary that maps node name
                to index.
        """
        types = self.get_list_of_node_types()
        if type not in types:
            raise ValueError(type, " is not a valid node type.")
        for nodes_by_type in self.get_nodes_by_type():
            if nodes_by_type[0].get_node_type() == type:
                nodes_names_by_type = [x.name for x in nodes_by_type]
                return dict(zip(nodes_names_by_type, range(len(nodes_by_type))))

    def get_node_index_to_name_dict(self, type):
        """
        Return a type-dependent dictionary that maps the node index to its
        name.

        Returns:
            (dict{int: str}): A dictionary that maps node index
                to name.
        """
        for nodes_by_type in self.get_nodes_by_type():
            if nodes_by_type[0].get_node_type() == type:
                nodes_names_by_type = [x.name for x in nodes_by_type]
                return dict(zip(range(len(nodes_by_type)), nodes_names_by_type))

    def get_edge_names(self):
        return [edge.name for edge in self.edges]
    
    def get_edge_index_matrices(self):
        """
        Return the edge connectivity matrix, which defines each edge connection
        to each node. This matrix is the 'edge_index' matrix passed to the PyTorch
        Geometric Data class: 
        https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.data.Data.html#torch_geometric.data.Data. 
        However, it will need to be converted to a torch.Tensor first.

        Returns:
            (list[np.array]): Multiple matrices, as outlined below:
                data['rod', 'connect', 'endcap'].edge_index -> [2, X]
                data['endcap', 'connect', 'rod'].edge_index -> [2, X]
                data['tendon', 'connect', 'endcap'].edge_index -> [2, Y]
                data['endcap', 'connect', 'tendon'].edge_index -> [2, Y]
        """
        def add_to_matrix(matrix, vector):
            """
            Helper function for appending to a numpy
            matrix along the 1st axis.
            """
            if matrix is None:
                matrix = vector
            else:
                matrix = np.concatenate((matrix, vector), axis=1)
            return matrix
        # Get the name to index dictionary
        node_dict = self.get_node_name_to_index_dict()
        # Define all edge matrices
        rod_to_endcap_matrix = None
        tendon_to_endcap_matrix = None
        # Iterate through edges
        for edge in self.edges:
            # Get the nodes for the parent and the child
            parent_name, child_name = edge.get_connection()
            parent_node: HeteroRobotGraph.Node = self.get_node(parent_name)
            child_node: HeteroRobotGraph.Node = self.get_node(child_name)
            # Get their types and indices
            parent_type = parent_node.get_node_type()
            child_type = child_node.get_node_type()
            parent_index = node_dict[parent_name]
            child_index = node_dict[child_name]
            # Add to the corresponding matrix
            edge_vecor = np.array([[parent_index], [child_index]])
            if parent_type == 'rod' and child_type == 'endcap':
                rod_to_endcap_matrix = add_to_matrix(rod_to_endcap_matrix, edge_vecor)
            elif parent_type == 'tendon' and child_type == 'endcap':
                tendon_to_endcap_matrix = add_to_matrix(tendon_to_endcap_matrix, edge_vecor)
            else:
                raise Exception("Edge not possible")
        # Create the last two matrices
        endcap_to_rod_matrix = rod_to_endcap_matrix[[1, 0]]
        endcap_to_tendon_matrix = tendon_to_endcap_matrix[[1, 0]]
        return rod_to_endcap_matrix, endcap_to_rod_matrix, tendon_to_endcap_matrix, endcap_to_tendon_matrix
        
    def get_edge_attr_matrices(self):
        """
        Return the edge attribute matrices.
        Encode additional information about the edges in the graph

        Returns:
            (list[np.array]): Multiple matrices, as outlined below, where N
                is the number of edge attributes. Currently, N is 7, with 1
                attribute for mass, and 6 for the inertia matrix:
                data['rod', 'connect', 'endcap'].edge_attr -> [X, 1]
                data['endcap', 'connect', 'rod'].edge_attr -> [X, 1]
                data['tendon', 'connect', 'endcap'].edge_attr -> None
                data['endcap', 'connect', 'tendon'].edge_attr -> None
        """
        def add_edge_attributes (edge, matrix: np.array, index: int) -> np.array:
            attr = [0.6]
            matrix[index] = attr
            return matrix
        # Get the edge index matrices
        re, er, te, et = self.get_edge_index_matrices()
        # Get the name to index dictionary
        node_dict = self.get_node_name_to_index_dict()
        # Define all edge attribute matrices
        rod_to_endcap_matrix = np.ones([re.shape[1], 1])
        tendon_to_endcap_matrix = []
        endcap_to_tendon_matrix = []
        # Iterate through edges
        for edge in self.edges:
            # Get the nodes for the parent and the child
            parent_name, child_name = edge.get_connection()
            parent_node: HeteroRobotGraph.Node = self.get_node(parent_name)
            child_node: HeteroRobotGraph.Node = self.get_node(child_name)
            # Get their types and indices
            parent_type = parent_node.get_node_type()
            child_type = child_node.get_node_type()
            parent_index = node_dict[parent_name]
            child_index = node_dict[child_name]
            # Add their info to the corresponding matrix
            if parent_type == 'rod' and child_type == 'endcap':
                for j in range(0, len(re[0])):
                    if re[0][j] == parent_index and re[1][j] == child_index:
                        rod_to_endcap_matrix = add_edge_attributes(edge, rod_to_endcap_matrix, j)
            elif parent_type == 'tendon' and child_type == 'endcap':
                pass
            else:
                raise Exception("No attribute required.")
        # Create the remaining matrices
        endcap_to_rod_matrix = rod_to_endcap_matrix
        return rod_to_endcap_matrix, endcap_to_rod_matrix, tendon_to_endcap_matrix, endcap_to_tendon_matrix

def create_robot_graph():
    tensegrity = HeteroRobotGraph()

    # Create Nodes
    s0 = HeteroRobotGraph.Node('s0', 'endcap', ['r01s0', 'td0s0', 'td1s0', 'td7s0'], None)
    s1 = HeteroRobotGraph.Node('s1', 'endcap', ['r01s1', 'td3s1', 'td4s1', 'td6s1'], None)
    s2 = HeteroRobotGraph.Node('s2', 'endcap', ['r23s2', 'td1s2', 'td2s2', 'td8s2'], None)
    s3 = HeteroRobotGraph.Node('s3', 'endcap', ['r23s3', 'td4s3', 'td5s3', 'td7s3'], None)
    s4 = HeteroRobotGraph.Node('s4', 'endcap', ['r45s4', 'td0s4', 'td2s4', 'td6s4'], None)
    s5 = HeteroRobotGraph.Node('s5', 'endcap', ['r45s5', 'td3s5', 'td5s5', 'td8s5'], None)
    tensegrity.add_nodes([s0, s1, s2, s3, s4, s5])
    td0 = HeteroRobotGraph.Node('td0', 'tendon', None, ['td0s0', 'td0s4'])
    td1 = HeteroRobotGraph.Node('td1', 'tendon', None, ['td1s0', 'td1s2'])
    td2 = HeteroRobotGraph.Node('td2', 'tendon', None, ['td2s2', 'td2s4'])
    td3 = HeteroRobotGraph.Node('td3', 'tendon', None, ['td3s1', 'td3s5'])
    td4 = HeteroRobotGraph.Node('td4', 'tendon', None, ['td4s1', 'td4s3'])
    td5 = HeteroRobotGraph.Node('td5', 'tendon', None, ['td5s3', 'td5s5'])
    td6 = HeteroRobotGraph.Node('td6', 'tendon', None, ['td6s1', 'td6s4'])
    td7 = HeteroRobotGraph.Node('td7', 'tendon', None, ['td7s0', 'td7s3'])
    td8 = HeteroRobotGraph.Node('td8', 'tendon', None, ['td8s2', 'td8s5'])
    tensegrity.add_nodes([td0, td1, td2, td3, td4, td5, td6, td7, td8])
    r01 = HeteroRobotGraph.Node('r01', 'rod', None, ['r01s0', 'r01s1'])
    r23 = HeteroRobotGraph.Node('r23', 'rod', None, ['r23s2', 'r23s3'])
    r45 = HeteroRobotGraph.Node('r45', 'rod', None, ['r45s4', 'r45s5'])
    tensegrity.add_nodes([r01, r23, r45])

    # Create Edges
    endcaps = tensegrity.get_nodes_by_type()[0]
    for endcap in endcaps:
        for edge_name in endcap.edge_parents:
            edge = HeteroRobotGraph.Edge(edge_name, edge_name[:3], edge_name[3:])
            tensegrity.add_edge(edge)

    # tensegrity.display_graph_info()
    return tensegrity

# def main():
#     create_robot_graph()

# if __name__ == "__main__":
#     main()
    

    


        