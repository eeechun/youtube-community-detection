import networkx as nx
from cdlib import algorithms
from cdlib.utils import convert_graph_formats
from tqdm import tqdm
import json

def load_graph(edge_file):
    G = nx.read_edgelist(edge_file, nodetype=int)
    return G

def run_slpa_on_graph(G: nx.Graph, t=20, r=0.05):
    g_nx = convert_graph_formats(G, nx.Graph)
    result = algorithms.slpa(g_nx, t=t, r=r)
    return result.communities

def main():
    edge_file = "top5000_graph.txt"  # <-- 改成你的實際檔案路徑
    G = load_graph(edge_file)

    print("Running SLPA on graph...")
    communities = run_slpa_on_graph(G, t=20, r=0.05)

    for idx, comm in enumerate(tqdm(communities, desc="SLPA Communities")):
        print(f"Community {idx+1}: {comm}")

    with open("slpa_communities.json", "w") as f:
        json.dump(communities, f)

if __name__ == "__main__":
    main()