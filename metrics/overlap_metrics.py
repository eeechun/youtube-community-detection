"""Overlap metrics for community analysis."""

import logging
from dataclasses import dataclass
from typing import Dict, List, Set, Optional

import networkx as nx

from core.graph_utils import GraphUtils

logger = logging.getLogger(__name__)


@dataclass
class CoverageResult:
    """Result of coverage analysis."""
    
    coverage: float
    internal_edges: int
    total_edges: int
    coverage_on_subgraph: float
    subgraph_edges: int
    subgraph_nodes: int


@dataclass
class OverlapResult:
    """Result of overlap analysis."""
    
    node_overlap_distribution: Dict[int, int]
    max_overlaps: int
    average_overlaps: float
    nodes_in_multiple_communities: int
    total_unique_nodes: int


class OverlapMetrics:
    """Calculator for overlap-based community metrics."""
    
    def __init__(self, graph: nx.Graph):
        """Initialize with a graph.
        
        Args:
            graph: NetworkX graph for analysis
        """
        self.graph = graph
    
    def calculate_coverage(self, communities: List[Set[int]]) -> CoverageResult:
        """Calculate coverage metrics for communities.
        
        Coverage measures what fraction of edges are covered by communities.
        
        Args:
            communities: List of communities
            
        Returns:
            CoverageResult with coverage metrics
        """
        coverage = GraphUtils.calculate_coverage(self.graph, communities)
        internal_edges = self._count_internal_edges(communities)
        
        subgraph_coverage, subgraph_edges, subgraph_nodes = GraphUtils.calculate_subgraph_coverage(
            self.graph, communities
        )
        
        return CoverageResult(
            coverage=coverage,
            internal_edges=internal_edges,
            total_edges=self.graph.number_of_edges(),
            coverage_on_subgraph=subgraph_coverage,
            subgraph_edges=subgraph_edges,
            subgraph_nodes=subgraph_nodes
        )
    
    def calculate_node_overlap(self, communities: List[Set[int]]) -> OverlapResult:
        """Calculate node overlap statistics.
        
        Args:
            communities: List of communities
            
        Returns:
            OverlapResult with overlap statistics
        """
        overlap_stats = GraphUtils.get_node_overlap_stats(communities)
        
        node_counts = overlap_stats['node_counts']
        overlap_distribution = overlap_stats['overlap_distribution']
        
        max_overlaps = max(node_counts.values()) if node_counts else 0
        average_overlaps = sum(node_counts.values()) / len(node_counts) if node_counts else 0.0
        multiple_communities = sum(1 for count in node_counts.values() if count > 1)
        
        return OverlapResult(
            node_overlap_distribution=overlap_distribution,
            max_overlaps=max_overlaps,
            average_overlaps=average_overlaps,
            nodes_in_multiple_communities=multiple_communities,
            total_unique_nodes=len(node_counts)
        )
    
    def calculate_overlapping_modularity(self, communities: List[Set[int]]) -> Optional[float]:
        """Calculate overlapping modularity using CDlib.
        
        Args:
            communities: List of communities
            
        Returns:
            Overlapping modularity value, or None if calculation fails
        """
        try:
            from cdlib import evaluation, NodeClustering
            from cdlib.utils import convert_graph_formats
            
            valid_communities = [community for community in communities if len(community) >= 2]
            
            if not valid_communities:
                logger.warning("No valid communities for modularity calculation")
                return None
            
            graph_cdlib = convert_graph_formats(self.graph, nx.Graph)
            node_clustering = NodeClustering(valid_communities, graph_cdlib, method_name="custom")
            
            result = evaluation.modularity_overlap(graph_cdlib, node_clustering)
            return result.score
            
        except ImportError:
            logger.error("CDlib not available for overlapping modularity calculation")
            return None
        except Exception as e:
            logger.error(f"Error calculating overlapping modularity: {e}")
            return None
    
    def calculate_filtered_overlapping_modularity(self, 
                                                communities: List[Set[int]], 
                                                min_size: int = 3) -> Optional[float]:
        """Calculate overlapping modularity on filtered communities.
        
        Args:
            communities: List of communities
            min_size: Minimum community size to include
            
        Returns:
            Overlapping modularity value, or None if calculation fails
        """
        filtered_communities = [community for community in communities 
                              if len(community) >= min_size]
        
        if not filtered_communities:
            logger.warning(f"No communities with size >= {min_size}")
            return None
        
        return self.calculate_overlapping_modularity(filtered_communities)
    
    def calculate_subgraph_overlapping_modularity(self, 
                                                communities: List[Set[int]], 
                                                min_size: int = 3) -> Optional[float]:
        """Calculate overlapping modularity on community subgraph.
        
        Args:
            communities: List of communities
            min_size: Minimum community size to include
            
        Returns:
            Overlapping modularity value on subgraph, or None if calculation fails
        """
        filtered_communities = [community for community in communities 
                              if len(community) >= min_size]
        
        if not filtered_communities:
            logger.warning(f"No communities with size >= {min_size}")
            return None
        
        subgraph = GraphUtils.create_community_subgraph(self.graph, filtered_communities)
        
        if subgraph.number_of_nodes() == 0:
            logger.warning("Empty subgraph for modularity calculation")
            return None
        
        overlap_calculator = OverlapMetrics(subgraph)
        return overlap_calculator.calculate_overlapping_modularity(filtered_communities)
    
    def calculate_jaccard_similarity(self, community1: Set[int], community2: Set[int]) -> float:
        """Calculate Jaccard similarity between two communities.
        
        Args:
            community1: First community
            community2: Second community
            
        Returns:
            Jaccard similarity (0.0 to 1.0)
        """
        intersection = len(community1.intersection(community2))
        union = len(community1.union(community2))
        
        return intersection / union if union > 0 else 0.0
    
    def calculate_community_overlap_matrix(self, communities: List[Set[int]]) -> List[List[float]]:
        """Calculate pairwise overlap matrix for communities.
        
        Args:
            communities: List of communities
            
        Returns:
            Matrix of Jaccard similarities between communities
        """
        n = len(communities)
        matrix = [[0.0] * n for _ in range(n)]
        
        for i in range(n):
            for j in range(i, n):
                similarity = self.calculate_jaccard_similarity(communities[i], communities[j])
                matrix[i][j] = similarity
                matrix[j][i] = similarity
        
        return matrix
    
    def _count_internal_edges(self, communities: List[Set[int]]) -> int:
        """Count total internal edges across all communities.
        
        Args:
            communities: List of communities
            
        Returns:
            Total number of internal edges
        """
        internal_edges = set()
        
        for community in communities:
            for node in community:
                if node not in self.graph:
                    continue
                    
                for neighbor in self.graph.neighbors(node):
                    if neighbor in community and node < neighbor:
                        internal_edges.add((node, neighbor))
        
        return len(internal_edges)