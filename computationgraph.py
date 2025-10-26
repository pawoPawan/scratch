from graphviz import Digraph
from value import Value
import os

# Create graph directory if it doesn't exist
os.makedirs('graph', exist_ok=True)

def trace(root):
    """Build a set of all nodes and edges in the graph"""
    nodes, edges = set(), set()
    
    def build(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                build(child)
    
    build(root)
    return nodes, edges

def draw_graph(root, format='png', rankdir='LR', filename='computation_graph'):
    """
    Draw the computation graph for a Value object.
    
    Args:
        root: The output Value node to visualize
        format: Output format ('png', 'pdf', 'svg', etc.)
        rankdir: Direction of graph layout ('LR' for left-right, 'TB' for top-bottom)
        filename: Output filename (without extension)
    """
    dot = Digraph(format=format, graph_attr={'rankdir': rankdir})
    
    nodes, edges = trace(root)
    
    # Add nodes
    for n in nodes:
        # Create label with data and gradient
        label = f"{n.label if n.label else ''}\ndata={n.data:.4f}\ngrad={n.grad:.4f}"
        
        # Style the node
        dot.node(
            name=str(id(n)),
            label=label,
            shape='record',
            style='filled',
            fillcolor='lightblue'
        )
        
        # If this node has an operation, create an operation node
        if n.op:
            op_id = str(id(n)) + n.op
            dot.node(
                name=op_id,
                label=n.op,
                shape='circle',
                style='filled',
                fillcolor='lightgray'
            )
            # Connect operation node to the result
            dot.edge(op_id, str(id(n)))
    
    # Add edges
    for n1, n2 in edges:
        # Connect input nodes to operation node
        if n2.op:
            op_id = str(id(n2)) + n2.op
            dot.edge(str(id(n1)), op_id)
    
    # Render and save (prepend graph/ directory)
    output_path = os.path.join('graph', filename)
    dot.render(output_path, cleanup=True)
    print(f"Graph saved as {output_path}.{format}")
    
    return dot

def draw_graph_simple(root, format='png', rankdir='LR', filename='computation_graph_simple'):
    """
    Draw a simpler computation graph without separate operation nodes.
    
    Args:
        root: The output Value node to visualize
        format: Output format ('png', 'pdf', 'svg', etc.)
        rankdir: Direction of graph layout ('LR' for left-right, 'TB' for top-bottom)
        filename: Output filename (without extension)
    """
    dot = Digraph(format=format, graph_attr={'rankdir': rankdir})
    
    nodes, edges = trace(root)
    
    # Add nodes
    for n in nodes:
        # Create label with data and gradient
        label = f"{n.label if n.label else 'Value'}\ndata={n.data:.4f}\ngrad={n.grad:.4f}"
        
        # Color leaf nodes (inputs) differently
        fillcolor = 'lightgreen' if len(n._prev) == 0 else 'lightblue'
        
        # Style the node
        dot.node(
            name=str(id(n)),
            label=label,
            shape='record',
            style='filled',
            fillcolor=fillcolor
        )
    
    # Add edges with operation labels
    for n1, n2 in edges:
        dot.edge(str(id(n1)), str(id(n2)), label=n2.op)
    
    # Render and save (prepend graph/ directory)
    output_path = os.path.join('graph', filename)
    dot.render(output_path, cleanup=True)
    print(f"Graph saved as {output_path}.{format}")
    
    return dot

def visualize_graph(root, view=False, **kwargs):
    """
    Convenience function to visualize a computation graph.
    Returns the Digraph object which can be displayed in Jupyter notebooks.
    
    Args:
        root: The output Value node to visualize
        view: If True, opens the graph in default viewer
        **kwargs: Additional arguments to pass to draw_graph_simple
    """
    filename = kwargs.pop('filename', 'temp_graph')
    dot = draw_graph_simple(root, filename=filename, **kwargs)
    
    if view:
        try:
            import platform
            output_path = os.path.join('graph', filename)
            if platform.system() == 'Darwin':  # macOS
                os.system(f'open {output_path}.png')
            elif platform.system() == 'Linux':
                os.system(f'xdg-open {output_path}.png')
            elif platform.system() == 'Windows':
                os.system(f'start {output_path}.png')
        except:
            print("Could not open viewer")
    
    return dot

def print_graph_text(root, indent="", is_last=True, visited=None):
    """
    Print a text-based representation of the computation graph.
    Useful when graphviz is not available.
    
    Args:
        root: The output Value node to visualize
    """
    if visited is None:
        visited = set()
        print("\n=== Computation Graph (Text) ===\n")
    
    # Avoid infinite loops
    node_id = id(root)
    if node_id in visited:
        marker = "└── " if is_last else "├── "
        label = root.label if root.label else f"Value({root.data:.4f})"
        print(f"{indent}{marker}{label} [ALREADY SHOWN]")
        return
    
    visited.add(node_id)
    
    # Print current node
    marker = "└── " if is_last else "├── "
    label = root.label if root.label else f"Value"
    op_str = f" [{root.op}]" if root.op else ""
    print(f"{indent}{marker}{label}{op_str}: data={root.data:.4f}, grad={root.grad:.4f}")
    
    # Print children
    children = list(root._prev)
    if children:
        extension = "    " if is_last else "│   "
        for i, child in enumerate(children):
            is_last_child = (i == len(children) - 1)
            print_graph_text(child, indent + extension, is_last_child, visited)