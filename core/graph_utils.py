"""Graph utility functions for community analysis."""

import logging
from typing import List, Set, Tuple

import networkx as nx

logger = logging.getLogger(__name__)


class GraphUtils:
    """Utility functions for graph operations."""
    
    @staticmethod
    def get_community_stats(graph: nx.Graph, community: Set[int]) -> Tuple[int, int, int]:
        """Calculate basic statistics for a community.
        
        Args:
            graph: NetworkX graph
            community: Set of node IDs in the community
            
        Returns:
            Tuple of (community_size, internal_edges, boundary_edges)
        """
        community_size = len(community)
        internal_edges = 0
        boundary_edges = 0
        
        for node in community:
            if node not in graph:
                continue
                
            for neighbor in graph.neighbors(node):
                if neighbor in community and node < neighbor:
                    internal_edges += 1
                elif neighbor not in community:
                    boundary_edges += 1
        
        return community_size, internal_edges, boundary_edges
    
    @staticmethod
    def filter_valid_nodes(graph: nx.Graph, community: Set[int]) -> Set[int]:
        """Filter community nodes that exist in the graph.
        
        Args:
            graph: NetworkX graph
            community: Set of node IDs
            
        Returns:
            Set of valid node IDs that exist in the graph
        """
        return {node for node in community if node in graph}
    
    @staticmethod
    def get_nodes_in_communities(communities: List[Set[int]]) -> Set[int]:
        """Get all nodes that participate in any community.
        
        Args:
            communities: List of communities
            
        Returns:
            Set of all nodes in communities
        """
        return set().union(*communities) if communities else set()
    
    @staticmethod
    def create_community_subgraph(graph: nx.Graph, communities: List[Set[int]]) -> nx.Graph:
        """Create subgraph containing only nodes in communities.
        
        Args:
            graph: Original graph
            communities: List of communities
            
        Returns:
            Subgraph containing only community nodes
        """
        community_nodes = GraphUtils.get_nodes_in_communities(communities)
        valid_nodes = {node for node in community_nodes if node in graph}
        
        if not valid_nodes:
            logger.warning("No valid community nodes found in graph")
            return nx.Graph()
        
        subgraph = graph.subgraph(valid_nodes).copy()
        logger.info(f"Created subgraph: {subgraph.number_of_nodes()} nodes, {subgraph.number_of_edges()} edges")
        
        return subgraph
    
    @staticmethod
    def calculate_coverage(graph: nx.Graph, communities: List[Set[int]]) -> float:
        """Calculate coverage: fraction of edges within communities.
        
        Args:
            graph: NetworkX graph
            communities: List of communities
            
        Returns:
            Coverage value (0.0 to 1.0)
        """
        if graph.number_of_edges() == 0:
            return 0.0
        
        internal_edges = set()
        
        for community in communities:
            for node in community:
                if node not in graph:
                    continue
                    
                for neighbor in graph.neighbors(node):
                    if neighbor in community and node < neighbor:
                        internal_edges.add((node, neighbor))
        
        coverage = len(internal_edges) / graph.number_of_edges()
        return coverage
    
    @staticmethod
    def calculate_subgraph_coverage(graph: nx.Graph, communities: List[Set[int]]) -> Tuple[float, int, int]:
        """Calculate coverage on subgraph of community nodes.
        
        Args:
            graph: NetworkX graph
            communities: List of communities
            
        Returns:
            Tuple of (coverage, subgraph_edges, subgraph_nodes)
        """
        subgraph = GraphUtils.create_community_subgraph(graph, communities)
        
        if subgraph.number_of_edges() == 0:
            return 0.0, 0, subgraph.number_of_nodes()
        
        coverage = GraphUtils.calculate_coverage(subgraph, communities)
        return coverage, subgraph.number_of_edges(), subgraph.number_of_nodes()
    
    @staticmethod
    def get_node_overlap_stats(communities: List[Set[int]]) -> dict:
        """Calculate node overlap statistics across communities.
        
        Args:
            communities: List of communities
            
        Returns:
            Dictionary with overlap statistics
        """
        from collections import Counter
        
        all_nodes = [node for community in communities for node in community]
        node_counts = Counter(all_nodes)
        overlap_distribution = Counter(node_counts.values())
        
        return {
            'node_counts': dict(node_counts),
            'overlap_distribution': dict(overlap_distribution),
            'total_unique_nodes': len(node_counts),
            'total_node_assignments': len(all_nodes)
        }
    
    @staticmethod
    def validate_communities(graph: nx.Graph, communities: List[Set[int]]) -> List[Set[int]]:
        """Validate and filter communities based on graph nodes.
        
        Args:
            graph: NetworkX graph
            communities: List of communities to validate
            
        Returns:
            List of valid communities with existing nodes only
        """
        valid_communities = []
        
        for i, community in enumerate(communities):
            valid_nodes = GraphUtils.filter_valid_nodes(graph, community)
            
            if len(valid_nodes) >= 2:
                valid_communities.append(valid_nodes)
            else:
                logger.debug(f"Skipping community {i}: only {len(valid_nodes)} valid nodes")
        
        logger.info(f"Validated {len(valid_communities)} out of {len(communities)} communities")
        return valid_communities