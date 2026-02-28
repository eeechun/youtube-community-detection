def load_communities(filepath):
    """Read communities from file, one community per line (nodes separated by spaces)"""
    communities = []
    all_nodes = set()
    with open(filepath, 'r') as f:
        for line in f:
            nodes = set(map(int, line.strip().split()))
            communities.append(nodes)
            all_nodes.update(nodes)
    return communities, all_nodes

def filter_graph(graph_file, output_file, allowed_nodes):
    """Filter edges, retaining only those where both endpoints are in allowed_nodes"""
    with open(graph_file, 'r') as fin, open(output_file, 'w') as fout:
        for line in fin:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            u, v = map(int, parts)
            if u in allowed_nodes and v in allowed_nodes:
                fout.write(f"{u}\t{v}\n")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Filter edges in a graph to retain only those between community nodes.")
    parser.add_argument("--graph", type=str, required=True, help="Path to original edge list file (e.g., graph.txt)")
    parser.add_argument("--community", type=str, required=True, help="Path to ground truth community file")
    parser.add_argument("--output", type=str, default="filtered_graph.txt", help="Path to output filtered edge list")

    args = parser.parse_args()

    print("Loading communities...")
    communities, allowed_nodes = load_communities(args.community)
    print(f"Total nodes in communities: {len(allowed_nodes)}")

    print("Filtering edges...")
    filter_graph(args.graph, args.output, allowed_nodes)
    print(f"Filtered graph saved to {args.output}")